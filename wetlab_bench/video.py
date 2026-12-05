"""Film an episode with the rule checklist on screen.

``Film`` is handed to ``scripted.run(recorder=...)`` (anything with ``capture(cell, script)`` works).
Each frame shows the bench, a close view of the dish from above, the checklist with the moment a
rule broke, and the live numbers the rules are judged on.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from wetlab_bench.rules import RULES
from wetlab_bench.workcell import CONTROL_DT

WIDTH, HEIGHT, INSET = 1280, 720, 300
GREEN, RED, GREY, WHITE, AMBER = (60, 200, 110), (235, 70, 60), (150, 150, 155), (245, 245, 245), (240, 180, 60)


def _font(size: int):
    from PIL import ImageFont

    for path in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/Library/Fonts/Arial.ttf"):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


class Film:
    def __init__(self, path: str | Path | None = None, title: str = "", subtitle: str = "", every: int = 2, view: tuple = (0.40, 0.0, 0.06, 0.9, 15.0, -40.0), stills: str | Path | None = None, stills_every_s: float = 1.0, note: str = ""):
        """Frames go straight to ``path`` (an .mp4) as they are drawn; only a few are kept in memory.

        ``view`` is look-at x, y, z, distance, azimuth and elevation of the main camera. ``note`` stays on
        screen for the whole clip and on the verdict: for a bench that is not the standard one.
        """
        self.note = note
        self.path = None if path is None else Path(path)
        self.stills_dir, self.stills_every_s, self._next_still = (None if stills is None else Path(stills)), stills_every_s, 0.0
        self.title, self.subtitle, self.every, self.view = title, subtitle, every, view
        self.count = 0  # frames written
        self.last = None  # the latest frame
        self.key = None  # the frame half a second after the first rule broke (the banner is up)
        self._key_at: float | None = None
        self._writer = None
        self._renderer = self._inset = None
        self._steps = 0
        self._banner: tuple | None = None  # (text, until time)
        self._seen: set = set()
        self._spilled, self._puddle = 0.0, None  # where spilled agar has landed, for drawing
        self.fonts = {size: _font(size) for size in (15, 18, 22, 30, 54)}

    @property
    def fps(self) -> float:
        return 1.0 / (CONTROL_DT * self.every)

    def _camera(self, lookat, distance, azimuth, elevation) -> mujoco.MjvCamera:
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = lookat
        camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
        return camera

    def _put(self, frame: np.ndarray, repeat: int = 1) -> None:
        if self.path is not None:
            if self._writer is None:
                import imageio.v2 as imageio

                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._writer = imageio.get_writer(self.path, fps=self.fps, quality=6, macro_block_size=8)
            for _ in range(repeat):
                self._writer.append_data(frame)
        self.count += repeat
        self.last = frame

    def capture(self, cell, script=None) -> None:
        self._steps += 1
        if (self._steps - 1) % self.every:
            return
        from PIL import Image, ImageDraw

        if self._renderer is None:
            self._renderer = mujoco.Renderer(cell.model, height=HEIGHT, width=WIDTH)
            self._inset = mujoco.Renderer(cell.model, height=INSET, width=INSET)
            self._options = mujoco.MjvOption()
            self._options.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        x, y, z, distance, azimuth, elevation = self.view
        self._track_spill(cell)
        self._renderer.update_scene(cell.data, self._camera((x, y, z), distance, azimuth, elevation), self._options)
        self._decorate(self._renderer.scene, cell)
        frame = Image.fromarray(self._renderer.render().copy())
        dish = cell.pos(cell.base_body)
        self._inset.update_scene(cell.data, self._camera((dish[0], dish[1] + 0.03, 0.02), 0.42, 0.0, -75.0), self._options)
        self._decorate(self._inset.scene, cell)
        inset = Image.fromarray(self._inset.render().copy())
        frame.paste(inset, (WIDTH - INSET - 12, 12))
        draw = ImageDraw.Draw(frame, "RGBA")
        draw.rectangle((WIDTH - INSET - 12, 12, WIDTH - 12, 12 + INSET), outline=(255, 255, 255, 255), width=2)
        draw.rectangle((WIDTH - INSET - 10, 14, WIDTH - INSET + 122, 36), fill=(0, 0, 0, 150))
        draw.text((WIDTH - INSET - 4, 16), "dish, from above", font=self.fonts[15], fill=WHITE)
        self._overlay(draw, cell, script)
        image = np.asarray(frame.convert("RGB"))
        if self.count == 0 and (self.title or self.subtitle):
            self._card(image, [(self.title, 54, WHITE), (self.subtitle, 22, WHITE)], seconds=2.0)
        self._put(image)
        if self.stills_dir is not None and cell.time >= self._next_still - 1e-9:
            self.stills_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(image).resize((960, 540), Image.LANCZOS).save(self.stills_dir / f"t{cell.time:05.1f}.jpg", quality=80)
            self._next_still += self.stills_every_s
        if self._key_at is None and cell.rules.violations:
            self._key_at = cell.time + 0.5
        if self.key is None and self._key_at is not None and cell.time >= self._key_at:
            self.key = image

    # -- things drawn into the 3D scene that are not bodies: the flame's zone, the stream, spilled agar --

    @staticmethod
    def _solid(scene, kind, size, pos, rgba) -> None:
        if scene.ngeom < scene.maxgeom:
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], kind, np.asarray(size, dtype=float), np.asarray(pos, dtype=float), np.eye(3).reshape(9), np.asarray(rgba, dtype=np.float32))
            scene.ngeom += 1

    @staticmethod
    def _rod(scene, start, end, radius, rgba) -> None:
        if scene.ngeom < scene.maxgeom:
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).reshape(9), np.asarray(rgba, dtype=np.float32))
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, np.asarray(start, dtype=float), np.asarray(end, dtype=float))
            scene.ngeom += 1

    def _stream(self, cell) -> list:
        """Points along the falling stream, from the liquid model's own lip position and exit velocity."""
        liquid = cell.liquid
        lip = liquid.stream_lip[0].numpy().astype(float)
        velocity = liquid.stream_velocity[0].numpy().astype(float)
        floor = 0.003
        fall = (velocity[2] + np.sqrt(max(velocity[2] ** 2 + 2 * 9.81 * max(lip[2] - floor, 0.0), 0.0))) / 9.81
        return [lip + velocity * t + np.array([0.0, 0.0, -0.5 * 9.81 * t * t]) for t in np.linspace(0.0, fall, 8)]

    def _track_spill(self, cell) -> None:
        spilled = cell.spilled_ml
        gained = spilled - self._spilled
        if gained > 1e-6 and cell.flow_ml_s > 0.05:
            landing = self._stream(cell)[-1][:2]
            self._puddle = landing if self._puddle is None else self._puddle + (landing - self._puddle) * gained / spilled
        self._spilled = spilled

    def _decorate(self, scene, cell) -> None:
        flat = mujoco.mjtGeom.mjGEOM_ELLIPSOID  # a very flat ellipsoid: a disc lying on the bench
        fx, fy = cell.flame_xy
        radius = cell.rules.spec.flame_radius_m
        self._solid(scene, flat, [radius, radius, 0.0003], [fx, fy, 0.0003], [1.0, 0.55, 0.12, 0.12])
        ring = [np.array([fx + radius * np.cos(a), fy + radius * np.sin(a), 0.0012]) for a in np.linspace(0.0, 2 * np.pi, 61)]
        for start, end in zip(ring[:-1], ring[1:]):
            self._rod(scene, start, end, 0.0011, [1.0, 0.6, 0.15, 0.9])
        if self._puddle is not None and self._spilled > 0.2:
            spread = float(np.sqrt(self._spilled * 1e-6 / (np.pi * 0.002)))  # a film 2 mm deep
            self._solid(scene, flat, [spread, spread, 0.002], [self._puddle[0], self._puddle[1], 0.0], [0.86, 0.60, 0.22, 0.9])
        if cell.flow_ml_s > 0.05:
            points = self._stream(cell)
            width = 0.0015 + 0.0002 * min(cell.flow_ml_s, 20.0)
            for start, end in zip(points[:-1], points[1:]):
                self._rod(scene, start, end, width, [0.90, 0.62, 0.20, 0.95])

    def _card(self, image: np.ndarray, lines: list, seconds: float) -> None:
        """Hold a dimmed copy of a frame with centred lines of (text, font size, colour) over it."""
        from PIL import Image, ImageDraw

        frame = Image.fromarray(image)
        draw = ImageDraw.Draw(frame, "RGBA")
        draw.rectangle((0, 0, WIDTH, HEIGHT), fill=(0, 0, 0, 165))
        y = 200
        for text, size, colour in lines:
            if text:
                draw.text((WIDTH // 2, y), text, font=self.fonts[size], fill=colour, anchor="mm")
            y += 62 if size >= 54 else 32
        self._put(np.asarray(frame.convert("RGB")), round(seconds * self.fps))

    def _overlay(self, draw, cell, script) -> None:
        rules, spec = cell.rules, cell.rules.spec
        labels = spec.labels()
        # checklist
        left, top, line = 14, 14, 25
        draw.rectangle((0, 0, 372, top + 46 + line * len(RULES) + 8), fill=(0, 0, 0, 150))
        draw.text((left, top), self.title or "Pouring an agar plate", font=self.fonts[22], fill=WHITE)
        draw.text((left, top + 26), f"t = {cell.time:5.1f} s", font=self.fonts[15], fill=GREY)
        if self.note:  # between the checklist and the inset, where nothing else is drawn
            width = draw.textlength(self.note, font=self.fonts[18])
            draw.rectangle((384, 12, 384 + width + 20, 44), fill=(0, 0, 0, 190), outline=AMBER, width=2)
            draw.text((394, 28), self.note, font=self.fonts[18], fill=AMBER, anchor="lm")
        for index, (rule, when, _) in enumerate(RULES):
            broken = rules.violations.get(rule)
            y = top + 50 + index * line
            if broken is not None:
                mark, colour, text = "x", RED, f"{labels[rule]}  ({broken['t']:.1f} s)"
            elif when == "end":
                mark, colour, text = "-", GREY, labels[rule]
            else:
                mark, colour, text = "ok", GREEN, labels[rule]
            draw.text((left, y), mark, font=self.fonts[18], fill=colour)
            draw.text((left + 34, y), text, font=self.fonts[18], fill=colour if broken is not None else WHITE)
            if broken is not None and rule not in self._seen:
                self._seen.add(rule)
                self._banner = (f"RULE BROKEN: {broken['detail']}", cell.time + 3.0)
        # live numbers
        bottom = HEIGHT - 76
        draw.rectangle((0, bottom, WIDTH, HEIGHT), fill=(0, 0, 0, 150))
        open_fraction = min(1.0, rules.open_s / spec.max_open_s)
        colour = RED if rules.open_s > spec.max_open_s else (AMBER if rules.is_open else GREEN)
        draw.text((14, bottom + 8), f"dish open {rules.open_s:4.1f} s of {spec.max_open_s:g} s allowed", font=self.fonts[18], fill=WHITE)
        draw.rectangle((14, bottom + 36, 314, bottom + 54), outline=WHITE, width=1)
        draw.rectangle((15, bottom + 37, 15 + int(298 * open_fraction), bottom + 53), fill=colour)
        draw.text((350, bottom + 8), f"in the dish {cell.dish_ml:4.1f} mL (target {spec.target_ml:g})", font=self.fonts[18], fill=WHITE)
        low, high = spec.fill_window_ml
        draw.rectangle((350, bottom + 36, 650, bottom + 54), outline=WHITE, width=1)
        scale = 298 / (high * 1.4)
        draw.rectangle((351 + int(low * scale), bottom + 37, 351 + int(high * scale), bottom + 53), fill=(60, 200, 110, 90))
        draw.rectangle((351, bottom + 40, 351 + int(min(cell.dish_ml, high * 1.4) * scale), bottom + 50), fill=RED if cell.dish_ml > high else AMBER)
        flame = np.asarray(cell.flame_xy)
        dish_cm = float(np.linalg.norm(cell.pos(cell.base_body)[:2] - flame)) * 100
        draw.text((690, bottom + 8), f"dish to flame {dish_cm:4.1f} cm (limit {spec.flame_radius_m * 100:g})", font=self.fonts[18], fill=RED if dish_cm > spec.flame_radius_m * 100 else WHITE)
        draw.text((690, bottom + 36), f"spilled {cell.spilled_ml:4.1f} mL    flask {cell.flask_ml:5.1f} mL at {float(cell.liquid.flask_temp[0]):.0f} C", font=self.fonts[18], fill=RED if cell.spilled_ml > spec.max_spill_ml else WHITE)
        phase = getattr(script, "phase", None)  # a policy may say what each arm is doing
        if isinstance(phase, dict):
            draw.text((1010, bottom + 8), f"right arm: {phase.get('pour', '')}", font=self.fonts[15], fill=GREY)
            draw.text((1010, bottom + 30), f"left arm: {phase.get('lid', '')}", font=self.fonts[15], fill=GREY)
        if self._banner is not None and cell.time < self._banner[1]:
            draw.rectangle((0, bottom - 60, WIDTH, bottom - 2), fill=(200, 30, 30, 225))  # low, so that it does not hide the dish
            draw.text((WIDTH // 2, bottom - 31), self._banner[0], font=self.fonts[30], fill=WHITE, anchor="mm")

    def verdict(self, report: dict, seconds: float = 3.5) -> None:
        """Hold the last frame with the verdict written over it."""
        if self.last is None:
            return
        passed = report["passed"]
        measured = report["measured"]
        lines = [
            ("PLATE ACCEPTED" if passed else "PLATE REJECTED", 54, GREEN if passed else RED),
            (f"{measured['dish_ml']:.1f} mL in the dish, open {measured['open_s']:.1f} s, {measured['spilled_ml']:.1f} mL spilled", 22, WHITE),
            (self.note, 22, AMBER),
        ]
        for rule in report["rules"]:
            if not rule["ok"]:
                lines.append((f"{rule['text']}  ->  {rule['detail']} (at {rule['t']:.1f} s)", 18, WHITE))
        if passed:
            lines.append((f"All {len(report['rules'])} rules kept.", 22, WHITE))
        self._card(self.last, lines, seconds)
        if self.key is None:
            self.key = self.last

    def still(self, path: str | Path, width: int | None = None) -> Path:
        """Save the frame that tells the story: just after the first rule broke, or the verdict."""
        from PIL import Image

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.fromarray(self.key if self.key is not None else self.last)
        if width is not None:
            image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
        image.save(path, quality=88)
        return path

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
        for renderer in (self._renderer, self._inset):
            if renderer is not None:
                renderer.close()
        self._writer = self._renderer = self._inset = None


def join(clips: list, out: str | Path) -> Path:
    """Put clips end to end without re-encoding (they share size, rate and codec)."""
    import subprocess
    import tempfile

    import imageio_ffmpeg

    out = Path(out)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as listing:
        listing.writelines(f"file '{Path(clip).resolve()}'\n" for clip in clips)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing.name, "-c", "copy", str(out)], check=True)
    Path(listing.name).unlink()
    return out


def contact_sheet(stills: list, out: str | Path, columns: int = 3, width: int = 1500) -> Path:
    """One picture of many stills, for a page that cannot play video."""
    from PIL import Image

    images = [Image.open(path) for path in stills]
    cell_w = width // columns
    cell_h = round(images[0].height * cell_w / images[0].width)
    rows = -(-len(images) // columns)
    sheet = Image.new("RGB", (cell_w * columns, cell_h * rows), (20, 20, 22))
    for index, image in enumerate(images):
        sheet.paste(image.resize((cell_w, cell_h), Image.LANCZOS), ((index % columns) * cell_w, (index // columns) * cell_h))
    out = Path(out)
    sheet.save(out, quality=85)
    return out
