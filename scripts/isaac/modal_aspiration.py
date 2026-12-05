"""Run the wet-lab RTX cameras and aspiration episodes on one Modal L40S.

From the repository root:
    uvx --from modal modal run --profile obk9 scripts/isaac/modal_aspiration.py --variant all

Use --variant smoke for just the two camera images. A full run records and
scores each episode together. Each run has a fresh local and Modal directory.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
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


def expected_artifacts(phase):
    if phase == "smoke":
        return ["smoke-workcell.png", "smoke-dish.png"]
    if phase in ("pass-physics", "pass-physics-slow"):
        return [f"{phase}.json"]
    if phase == "reel":
        return ["reel.mp4"]
    return [f"{phase}.mp4", f"{phase}.json"]


def run_recorder(project, out, phase, seed, seconds, tip_speed_scale=1.):
    args = {
        "pass-physics": ("--variant", "pass", "--physics-check"),
        "pass-physics-slow": ("--variant", "pass", "--physics-check"),
        "reel": ("--assemble-existing",),
    }.get(phase, ("--variant", phase))
    command = [
        "timeout", "--kill-after=15", str(seconds), ISAAC_LAB, "-p",
        str(project / "scripts/isaac/record_aspiration.py"),
        *args, "--seed", str(seed), "--out", str(out), "--tip-speed-scale", str(tip_speed_scale),
        "--asset-cache", str(STORE / "cabinet-cache"),
    ]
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
        if status == 0:
            missing = [name for name in expected_artifacts(phase)
                       if not (out / name).is_file() or (out / name).stat().st_size == 0]
            if missing:
                message = "Missing or empty recorder artifacts: " + ", ".join(missing)
                print(message, flush=True)
                log.write(message + "\n")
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


@app.function(
    image=image, gpu="L40S", cpu=8, memory=65536, max_containers=1,
    timeout=60 * 60, scaledown_window=2,
    volumes={str(STORE): volume, "/isaac-sim/kit/cache/nv_shadercache": shader_cache},
)
def render(run_id: str, variant: str, seed: int):
    if variant not in VARIANTS or Path(run_id).name != run_id or run_id in ("", ".", ".."):
        raise ValueError("Invalid render request")
    out = STORE / "runs" / run_id
    out.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + 55 * 60
    with tempfile.TemporaryDirectory() as tmp:
        # The room generator writes its derived USD alongside the packaged USD.
        project = Path(tmp) / "project"
        shutil.copytree(SOURCE, project)
        phases = ["pass-physics", "pass-physics-slow", *EPISODES, "reel"] if variant == "all" else [variant]
        sent = set()
        unexpected = False
        tip_speed_scale = 1.
        retry_approach = False
        for phase in phases:
            if phase == "pass-physics-slow" and not retry_approach:
                continue
            if phase == "reel" and unexpected:
                return
            remaining = int(deadline - time.monotonic())
            if remaining <= 0:
                (out / "deadline.log").write_text(f"55 minute limit reached before {phase}.\n")
                status = 124
            else:
                seconds = min(remaining, 23 * 60) if phase == "smoke" else remaining
                speed = .6 if phase == "pass-physics-slow" else tip_speed_scale
                status = run_recorder(project, out, phase, seed, seconds, speed)
            # Validate on actual PhysX before filming all four with identical
            # settings. Keep both scores if a slower approach is tried. A
            # scored mismatch still proceeds to film, including when both miss.
            if variant == "all" and phase in ("pass-physics", "pass-physics-slow"):
                score_path = out / f"{phase}.json"
                if score_path.is_file():
                    score = json.loads(score_path.read_text())
                    matched = score["matched_expected_outcome"]
                    if phase == "pass-physics":
                        retry_approach = not matched
                    elif matched:
                        tip_speed_scale = .6
                    print(f"{phase} measured failures: {score['broken']}. "
                          f"Recording tip speed scale: {tip_speed_scale:g}.", flush=True)
                    if not matched and status == 1:
                        status = 0
            volume.commit()
            current = {path.name for path in out.iterdir() if path.is_file()}
            yield status, sorted(current - sent)
            if status:
                # A scored, unexpected outcome is still a useful episode to watch.
                # A simulator or encoder failure needs investigation before retrying.
                if (phase not in EPISODES or f"{phase}-unexpected.mp4" not in current
                        or f"{phase}-unexpected.json" not in current):
                    return
                unexpected = True
            sent = current


@app.local_entrypoint()
def main(variant: str = "smoke", seed: int = 0, out: str = "runs/isaac_aspiration", reveal: bool = False):
    if variant not in VARIANTS:
        raise ValueError("Choose one of " + ", ".join(VARIANTS))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}-{variant}-{uuid4().hex[:8]}"
    local = Path(out).expanduser().resolve() / run_id
    local.mkdir(parents=True, exist_ok=False)
    print(f"Modal Volume {VOLUME_NAME} /runs/{run_id}\nLocal files {local}", flush=True)
    failed = 0
    for status, names in render.remote_gen(run_id, variant, seed):
        for name in names:
            target = local / name
            partial = target.with_name(name + ".part")
            with partial.open("wb") as dest:
                for chunk in volume.read_file(f"/runs/{run_id}/{name}"):
                    dest.write(chunk)
            partial.replace(target)
            if target.suffix == ".mp4":
                print(f"Ready to watch: {target}", flush=True)
                if reveal and sys.platform == "darwin":
                    subprocess.run(["open", "-R", str(target)], check=False)
                    reveal = False
        print(f"Downloaded {len(names)} files to {local}", flush=True)
        if status:
            failed = status
    if failed:
        raise RuntimeError(f"Recorder exited with code {failed}. Diagnostics and any footage are in {local}")
