"""Run the wet-lab RTX cameras and aspiration episodes on Modal L40S GPUs.

From the repository root:
    uvx --from modal modal run --profile obk9 scripts/isaac/modal_aspiration.py --variant all

Use --variant smoke for just the two camera images. A full run records and
scores each episode together. Each run has a fresh local and Modal directory.
Use --variant pass --view front for the operator's camera or --view inside for
a camera mounted inside the cabinet. Use --variant smoke to preview either view.
"""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Lock
from uuid import uuid4

import modal


app = modal.App("wetlab-isaac-aspiration")
VOLUME_NAME = "wetlab-isaac-aspiration"
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
# Modal's Isaac Lab rendering example warms this NVIDIA driver cache. Keep the
# version- and GPU-specific directory separate from the downloadable run files.
shader_cache = modal.Volume.from_name("wetlab-isaac-6-2-l40s-shaders", create_if_missing=True)
STORE = Path("/outputs")
SOURCE = Path("/opt/wetlab-source")
ISAAC_LAB = "/workspace/isaaclab/isaaclab.sh"
KIT_LOG_DIR = Path("/isaac-sim/kit/logs/Kit/IsaacLab/3.0")
EPISODES = ("pass", "scrape", "spill", "tip_contact")
VARIANTS = ("smoke", "pass-physics", *EPISODES, "all")
SINGLE_CAMERAS = {"front": "Front", "inside": "Inside"}
FALLBACK = "settled-rim"
EXPECTED = {"pass": set(), "scrape": {"floor"}, "spill": {"spill", "transfer"}, "tip_contact": {"tool_contact"}}
SHADER_SEED = Path("/opt/wetlab-shader-seed")

# Modal's Isaac Lab example uses the full NVIDIA image. GA uses a Kit-backed
# venv, so launch via the GA isaaclab.sh wrapper, which sets Kit's library paths.
# imageio-ffmpeg supplies the H.264 encoder omitted from the NVIDIA container.
image = (
    modal.Image.from_registry("nvcr.io/nvidia/isaac-lab:3.0.0", add_python="3.11")
    .entrypoint([])
    .env({"ACCEPT_EULA": "Y", "OMNI_KIT_ALLOW_ROOT": "1", "NVIDIA_DRIVER_CAPABILITIES": "all"})
    .run_commands(
        "uv pip install --python /opt/isaaclab-venv/bin/python imageio-ffmpeg==0.6.0",
        "/opt/isaaclab-venv/bin/python -c 'import PIL, scipy, imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())'",
    )
    .run_commands(
        "for ext in isaacsim.core.experimental.prims isaacsim.core.experimental.utils; do "
        "find -L /isaac-sim/exts /isaac-sim/extscache -maxdepth 3 -path \"*/$ext*/config/extension.toml\" "
        "-print -quit | grep . || exit 1; done"
    )
)

# The source mount is intentionally limited to the recorder and its deps.
# Packaged lab furniture is referenced from NVIDIA's public asset server.
PACKAGE_FILES = (
    "__init__.py", "spec.py", "layout.py",
    "assets/__init__.py", "assets/aspiration_station.py", "assets/aspiration_cabinet.py",
    "assets/generate_usd.py", "assets/usd_builder.py", "assets/lab_catalog.py", "assets/lab_room.py",
    "assets/usd/aspiration_*.usda", "assets/usd/dish_base.usda", "assets/usd/dish_lid.usda",
    "assets/usd/erlenmeyer_50_5ml.usda", "assets/usd/lab/textures/*.png",
    "assets/usd/class-ii-biosafety-cabinet-1-8-m-on-stand.glb",
    "tasks/__init__.py", "tasks/aspiration_contacts.py", "tasks/aspiration_media.py", "tasks/aspiration_plumbing.py",
    "tasks/isaac_aspiration_control.py",
)
if modal.is_local():
    root = Path(__file__).resolve().parents[2]
    image = image.add_local_file(
        root / "scripts/isaac/record_aspiration.py", str(SOURCE / "scripts/isaac/record_aspiration.py")
    ).add_local_dir(
        root / "wetlab_arena", str(SOURCE / "wetlab_arena"),
        ignore=~modal.FilePatternMatcher(*PACKAGE_FILES),
    )


def run_recorder(project, out, phase, seed, profile, view):
    physics = phase == "pass-physics"
    command = [
        "timeout", "--kill-after=15", str((23 if phase == "smoke" else 55) * 60),
        ISAAC_LAB, "-p", str(project / "scripts/isaac/record_aspiration.py"),
        "--variant", "pass" if physics else phase, "--seed", str(seed), "--out", str(out),
        "--asset-cache", str(project / "cabinet-cache"),
    ]
    if physics:
        command.append("--physics-check")
    if profile != "nominal":
        command.extend(["--reference-profile", profile])
    if view in SINGLE_CAMERAS:
        command.extend(["--view", view])
    # Stream Kit diagnostics to the dashboard and keep the log with the frames
    # if Kit fails or hits the hard deadline.
    with (out / f"{phase}.log").open("w") as log:
        try:
            with subprocess.Popen(
                command, cwd=project, env={**os.environ, "VIRTUAL_ENV": "/opt/isaaclab-venv",
                                           "PYTHONUNBUFFERED": "1"},
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
            ) as child:
                for line in child.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                status = child.wait()
        except OSError as exc:
            log.write(f"Recorder process failed: {exc}\n")
            status = 1
        if status:
            try:
                latest = max(KIT_LOG_DIR.glob("kit_*.log"), key=lambda p: p.stat().st_mtime_ns, default=None)
                if latest:
                    shutil.copyfile(latest, out / f"{phase}-{latest.name}")
                    log.write(f"Retained full Kit log {latest.name}\n")
            except OSError as exc:
                log.write(f"Could not retain the Kit log: {exc}\n")
        return status


def attempt_name(phase, profile):
    return f"{phase}-{profile}"


@app.function(
    image=image, gpu="L40S", cpu=8, memory=65536, max_containers=5,
    timeout=60 * 60, scaledown_window=2,
    volumes={str(STORE): volume, str(SHADER_SEED): shader_cache.with_mount_options(read_only=True)},
)
def render(run_id: str, phase: str, seed: int, profile: str = "nominal", view: str = "benchmark"):
    if (phase not in ("smoke", "pass-physics", *EPISODES) or profile not in ("nominal", FALLBACK)
            or view not in ("benchmark", *SINGLE_CAMERAS) or (view in SINGLE_CAMERAS and phase not in ("smoke", "pass"))
            or not run_id or run_id in (".", "..") or Path(run_id).name != run_id):
        raise ValueError("Invalid render attempt")
    key = attempt_name(phase, profile)
    out = STORE / "runs" / run_id / key
    out.mkdir(parents=True, exist_ok=False)
    print(f"[{key}] Starting on Modal L40S.", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp) / "project"
        shutil.copytree(SOURCE, project)
        if phase != "pass-physics":
            # Kit writes its driver cache. Each worker starts from the shared,
            # read-only warmed snapshot and writes to its own container.
            try:
                shutil.copytree(SHADER_SEED, "/isaac-sim/kit/cache/nv_shadercache",
                                dirs_exist_ok=True, ignore_dangling_symlinks=True)
            except OSError as error:
                print(f"[{key}] Starting with a partially warmed shader cache: {error}", flush=True)
        status = run_recorder(project, out, phase, seed, profile, view)
    volume.commit()
    return status, sorted(p.name for p in out.iterdir() if p.is_file()), modal.current_function_call_id()


def read_outcome(directory, phase, profile, seed, status, view="benchmark"):
    physics = phase == "pass-physics"
    variant = "pass" if physics else phase
    result = {"status": status, "phase": phase, "profile": profile, "seed": seed, "accepted": False}
    if phase == "smoke":
        cameras = (view,) if view in SINGLE_CAMERAS else ("workcell", "dish")
        result["accepted"] = status == 0 and all(
            (directory / f"smoke-{camera}.png").is_file() and (directory / f"smoke-{camera}.png").stat().st_size > 0
            for camera in cameras)
        return result
    scores = sorted(directory.glob("*.json"))
    if len(scores) != 1:
        result["error"] = f"Expected one scored episode, found {len(scores)}"
        return result
    score_path = scores[0]
    score = json.loads(score_path.read_text())
    backend = "Isaac Sim / PhysX" if physics else "Isaac Sim / PhysX / RTX Replicator"
    result.update(score=score_path.name, backend=score.get("backend"), broken=score.get("broken"),
                  measured=score.get("measured"), tip_speed_scale=score.get("tip_speed_scale"),
                  score_sha256=hashlib.sha256(score_path.read_bytes()).hexdigest())
    if view in SINGLE_CAMERAS:
        result["view"] = score.get("view")
        camera = score.get("camera") or {}
        result["camera"] = camera
        if (score_path.name != f"pass-{view}.json" or result["view"] != view
                or score.get("final_dish_level") is not True or score.get("final_dry_mesh") is not True):
            result["error"] = f"The {view} view requires a scored pass with a level, dry final dish"
            return result
        if (camera.get("prim") != f"/World/AspirationCameras/{SINGLE_CAMERAS[view]}"
                or camera.get("resolution") != [1920, 1080]
                or not all((directory / f"pass-{view}-{when}.png").is_file() for when in ("before", "after"))):
            result["error"] = f"Missing 1080p {view} camera metadata or inspection images"
            return result
    if not physics:
        clip = score_path.with_suffix(".mp4")
        if not clip.is_file() or not clip.stat().st_size or score.get("before_frame_s") is None:
            return result
        result.update(clip=clip.name, clip_sha256=hashlib.sha256(clip.read_bytes()).hexdigest())
    result["accepted"] = (status == 0 and score.get("matched_expected_outcome") is True
                          and score.get("seed") == seed and score.get("variant") == variant
                          and score.get("reference_profile", "nominal") == profile
                          and score.get("backend") == backend and score.get("ended") == "finished"
                          and score.get("passed") == (variant == "pass")
                          and set(score.get("broken", ())) == EXPECTED[variant])
    return result


def publish(src, target):
    # Local attempts and canonical episode names live on the same filesystem.
    if not target.exists():
        os.link(src, target)


@app.local_entrypoint()
def main(variant: str = "smoke", seed: int = 0, out: str = "runs/isaac_aspiration", reveal: bool = False,
         view: str = "benchmark"):
    if variant not in VARIANTS:
        raise ValueError("Choose one of " + ", ".join(VARIANTS))
    if view not in ("benchmark", *SINGLE_CAMERAS) or (view in SINGLE_CAMERAS and variant not in ("pass", "smoke")):
        raise ValueError("Use --view benchmark, or select --view front or inside with --variant pass or smoke")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    label = f"{variant}-{view}" if view in SINGLE_CAMERAS else variant
    run_id = f"{stamp}-{label}-{uuid4().hex[:8]}"
    local = Path(out).expanduser().resolve() / run_id
    local.mkdir(parents=True, exist_ok=False)
    remote_root = f"/runs/{run_id}"
    print(f"Modal Volume {VOLUME_NAME} {remote_root}\nLocal files {local}", flush=True)
    reveal_lock = Lock()

    def fetch(phase, profile):
        nonlocal reveal
        key = attempt_name(phase, profile)
        directory = local / "attempts" / key
        directory.mkdir(parents=True)
        status, names, call_id = render.remote(run_id, phase, seed, profile, view)
        # Download and reveal the motion clip before fetching logs or stills.
        for name in sorted(names, key=lambda n: (not n.endswith(".mp4"), n)):
            target = directory / name
            partial = directory / (name + ".part")
            with partial.open("wb") as dest:
                for chunk in volume.read_file(f"{remote_root}/{key}/{name}"):
                    dest.write(chunk)
            partial.replace(target)
            if view == "benchmark" and target.suffix == ".mp4":
                # Reserve canonical episode filenames for paired, verified scores.
                preview_name = (name if profile == "nominal" and name.endswith("-unexpected.mp4")
                                else f"{target.stem}-{profile}.mp4")
                preview = local / preview_name
                publish(target, preview)
                print(f"Ready to watch: {preview}", flush=True)
                with reveal_lock:
                    if reveal and sys.platform == "darwin":
                        reveal = False
                        subprocess.run(["open", "-R", str(preview)], check=False)
            if profile == "nominal" and (view == "benchmark" and variant != "all"
                                         or "-unexpected." in name or target.suffix == ".log"):
                publish(target, local / name)
        print(f"[{key}] Downloaded {len(names)} files.", flush=True)
        result = read_outcome(directory, phase, profile, seed, status, view)
        result["modal_call_id"] = call_id
        return result

    attempts = {}
    selected = {}
    submitted = set()
    with ThreadPoolExecutor(max_workers=5) as workers:
        pending = {}

        def launch(phase, profile="nominal"):
            submitted.add((phase, profile))
            pending[workers.submit(fetch, phase, profile)] = (phase, profile)

        if variant == "all":
            for phase in EPISODES:
                launch(phase)
            # Give the first diagnostic slot to the alternate so evidence can
            # unlock a replacement as soon as a nominal recording finishes.
            launch("pass-physics", FALLBACK)
            launch("pass-physics")
        else:
            launch(variant)
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                phase, profile = pending.pop(future)
                key = attempt_name(phase, profile)
                try:
                    result = future.result()
                except Exception as error:
                    result = {"status": 1, "accepted": False, "phase": phase, "profile": profile,
                              "error": f"{type(error).__name__}: {error}"}
                attempts[key] = result
                if result["accepted"] and (phase in EPISODES or view in SINGLE_CAMERAS):
                    selected[phase] = key
                    source = local / "attempts" / key
                    for path in source.glob(f"{phase}*"):
                        if path.suffix in (".json", ".mp4", ".png", ".jpg"):
                            publish(path, local / path.name)
                print(f"[{key}] Accepted={result['accepted']} "
                      f"{result.get('error', result.get('broken', ''))}", flush=True)
            if variant == "all" and attempts.get(attempt_name("pass-physics", FALLBACK), {}).get("accepted"):
                for phase in EPISODES:
                    if (phase not in selected and attempt_name(phase, "nominal") in attempts
                            and (phase, FALLBACK) not in submitted):
                        launch(phase, FALLBACK)

    manifest = {"run_id": run_id, "seed": seed, "view": view, "volume": VOLUME_NAME,
                "remote_root": remote_root, "selected_attempts": selected, "attempts": attempts}
    manifest_path = local / "attempts.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    uploads = [manifest_path]
    if view in SINGLE_CAMERAS and variant in selected:
        preview = local / (f"smoke-{view}.png" if variant == "smoke" else f"pass-{view}.mp4")
        uploads.append(preview)
        if variant == "pass":
            uploads.append(local / f"pass-{view}.json")
        print(f"Ready to watch: {preview}", flush=True)
        if reveal and sys.platform == "darwin":
            subprocess.run(["open", "-R", str(preview)], check=False)
    if variant == "all" and all(phase in selected for phase in EPISODES):
        subprocess.run([sys.executable, str(Path(__file__).with_name("record_aspiration.py")),
                        "--assemble-existing", "--out", str(local)], check=True)
        uploads.append(local / "reel.mp4")
        print(f"Ready to watch: {local / 'reel.mp4'}", flush=True)
    with volume.batch_upload() as batch:
        for path in uploads:
            batch.put_file(path, f"{remote_root}/{path.name}")
    if variant == "all" and len(selected) != len(EPISODES):
        missing = [p for p in EPISODES if p not in selected]
        raise RuntimeError(f"Missing scored recordings for {', '.join(missing)}. Attempts in {local}")
    if variant != "all" and not attempts[attempt_name(variant, "nominal")]["accepted"]:
        raise RuntimeError(f"The {variant} run did not produce its expected outcome. Evidence in {local}")
