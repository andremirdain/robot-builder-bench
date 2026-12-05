"""Pictures of a design and of an episode: what a designer gets to look at.

Four fixed views of the bench (three-quarter, top, front, side) are composed into one labelled
sheet. During an episode a ``Recorder`` keeps frames at a fixed rate and writes a strip of key
moments and, when asked, a video.
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

VIEWS = {
    # name: (azimuth, elevation, orthographic, label). A camera at azimuth a looks along (cos a, sin a).
    "three_quarter": (35.0, -30.0, False, "three-quarter, from the near right corner"),
    "top": (0.0, -89.9, True, "top: +X (away from you) is up, +Y is left"),
    "front": (0.0, -4.0, True, "front, looking along +X: +Y is left"),
    "side": (90.0, -4.0, True, "side, looking along +Y: +X is right"),
}


def _scene_bounds(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, float]:
    """Centre and radius of the robot, the labware and the task markers (not the bench, floor or grid)."""
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for geom in range(model.ngeom):
        name = model.geom(geom).name
        body = model.geom_bodyid[geom]
        if body == 0 and not name.startswith(("target_", "zone", "sill")):
            continue
        reach = min(float(model.geom_rbound[geom]), 0.12)
        low = np.minimum(low, data.geom_xpos[geom] - reach)
        high = np.maximum(high, data.geom_xpos[geom] + reach)
    if not np.all(np.isfinite(low)):
        return np.array([0.35, 0.0, 0.05]), 0.5
    low[2] = max(low[2], 0.0)
    centre = (low + high) / 2
    radius = max(0.20, float(np.linalg.norm(high - low)) / 2)
    return centre, radius


class Views:
    """Offscreen renderer with the four fixed views."""

    def __init__(self, model: mujoco.MjModel, width: int = 480, height: int = 360):
        self.model = model
        self.width, self.height = width, height
        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.options = mujoco.MjvOption()
        self.options.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self._frame = None

    def frame(self, data: mujoco.MjData) -> None:
        """Fix the framing on the current state (so that a video does not zoom about)."""
        self._frame = _scene_bounds(self.model, data)

    def image(self, data: mujoco.MjData, view: str = "three_quarter") -> np.ndarray:
        if self._frame is None:
            self.frame(data)
        centre, radius = self._frame
        azimuth, elevation, orthographic, _ = VIEWS[view]
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = centre
        camera.azimuth, camera.elevation = azimuth, elevation
        camera.orthographic = int(orthographic)
        fovy = float(self.model.vis.global_.fovy)
        # An orthographic view shows a slab `distance * tan(fovy / 2)` half-high; a perspective one needs room for depth.
        camera.distance = (1.05 if orthographic else 1.30) * radius / math.tan(math.radians(fovy / 2))
        self.renderer.update_scene(data, camera, self.options)
        return self.renderer.render().copy()

    def sheet(self, data: mujoco.MjData, title: str = "") -> "Image.Image":  # noqa: F821
        from PIL import Image, ImageDraw

        tiles = []
        for name in VIEWS:
            tile = Image.fromarray(self.image(data, name))
            draw = ImageDraw.Draw(tile)
            label = VIEWS[name][3]
            draw.rectangle((0, 0, 8 + 6 * len(label), 16), fill=(255, 255, 255))
            draw.text((4, 3), label, fill=(0, 0, 0))
            tiles.append(tile)
        sheet = Image.new("RGB", (2 * self.width, 2 * self.height + (18 if title else 0)), (255, 255, 255))
        offset = 18 if title else 0
        if title:
            ImageDraw.Draw(sheet).text((4, 3), title, fill=(0, 0, 0))
        for index, tile in enumerate(tiles):
            sheet.paste(tile, ((index % 2) * self.width, offset + (index // 2) * self.height))
        return sheet

    def close(self) -> None:
        self.renderer.close()


def render_start(model: mujoco.MjModel, data: mujoco.MjData, path: str | Path, title: str = "") -> Path:
    views = Views(model)
    try:
        sheet = views.sheet(data, title)
    finally:
        views.close()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path


class Recorder:
    """Keeps frames of an episode. Pass to ``Episode(recorder=...)``."""

    def __init__(self, fps: float = 10.0, view: str = "three_quarter", width: int = 480, height: int = 360, max_frames: int = 3000):
        self.fps, self.view = fps, view
        self.width, self.height = width, height
        self.max_frames = max_frames
        self.frames: list = []
        self.times: list = []
        self._views = None
        self._next = 0.0

    def capture(self, episode) -> None:
        if self._views is None:
            self._views = Views(episode.model, self.width, self.height)
            self._views.frame(episode.data)
        if episode.time + 1e-9 < self._next or len(self.frames) >= self.max_frames:
            return
        self._next += 1.0 / self.fps
        self.frames.append(self._views.image(episode.data, self.view))
        self.times.append(episode.time)

    def final_sheet(self, episode, title: str = ""):
        if self._views is None:
            self._views = Views(episode.model, self.width, self.height)
        return self._views.sheet(episode.data, title)

    def strip(self, count: int = 8, moments: list | None = None):
        """``count`` frames spread over the episode (plus the frames nearest to ``moments``), in one image."""
        from PIL import Image, ImageDraw

        if not self.frames:
            return None
        picks = {round(i * (len(self.frames) - 1) / max(1, count - 1)) for i in range(count)}
        for moment in moments or []:
            picks.add(int(np.argmin(np.abs(np.array(self.times) - moment))))
        picks = sorted(picks)[:12]
        columns = 4
        rows = math.ceil(len(picks) / columns)
        w, h = self.width // 2, self.height // 2
        sheet = Image.new("RGB", (columns * w, rows * h), (255, 255, 255))
        for slot, index in enumerate(picks):
            tile = Image.fromarray(self.frames[index]).resize((w, h))
            draw = ImageDraw.Draw(tile)
            draw.rectangle((0, 0, 58, 14), fill=(255, 255, 255))
            draw.text((3, 2), f"t={self.times[index]:.1f}s", fill=(0, 0, 0))
            sheet.paste(tile, ((slot % columns) * w, (slot // columns) * h))
        return sheet

    def video(self, path: str | Path) -> Path | None:
        if not self.frames:
            return None
        import imageio.v2 as imageio

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(path, fps=self.fps, macro_block_size=8) as writer:
            for frame in self.frames:
                writer.append_data(frame)
        return path

    def close(self) -> None:
        if self._views is not None:
            self._views.close()
            self._views = None
