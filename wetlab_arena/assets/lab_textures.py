"""Generate the tiling textures of the wet-lab room shell (floor, ceiling, bench top, wall paint).

    python -m wetlab_arena.assets.lab_textures

Needs numpy and Pillow, which the benchmark itself does not: the PNG files are committed next to
the USD files, and this script only has to be run again to change them. Everything is tileable
(the noise is filtered in the Fourier domain), and every map is authored for a known physical
size so the room generator can set texture coordinates in metres.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

TEXTURE_DIR = Path(__file__).parent / "usd" / "lab" / "textures"

# Physical edge length each texture covers, in metres. The room generator divides by these.
FLOOR_TILE_M = 0.3048  # 12 inch vinyl composition tile
FLOOR_TEXTURE_M = 4 * FLOOR_TILE_M
CEILING_TILE_M = 0.6
CEILING_TEXTURE_M = 2 * CEILING_TILE_M
EPOXY_TEXTURE_M = 1.0
WALL_TEXTURE_M = 1.0


def noise(size: int, low: float, high: float, rng: np.random.Generator, anisotropy: float = 1.0) -> np.ndarray:
    """Tileable band-limited noise in [0, 1]; ``low`` and ``high`` are in cycles per texture."""
    fy = np.fft.fftfreq(size)[:, None] * size
    fx = np.fft.rfftfreq(size)[None, :] * size
    radius = np.hypot(fx * anisotropy, fy)
    band = np.exp(-((radius / max(high, 1e-6)) ** 2)) * (1.0 - np.exp(-((radius / max(low, 1e-6)) ** 2)))
    field = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((size, size))) * band, s=(size, size))
    field -= field.min()
    return field / max(field.max(), 1e-12)


def normal_from_height(height: np.ndarray, strength: float) -> np.ndarray:
    """Tangent-space normal map (OpenGL convention, +Y up) of a tileable height field."""
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) * 0.5 * strength
    length = np.sqrt(dx * dx + dy * dy + 1.0)
    return np.stack([-dx / length, -dy / length, 1.0 / length], axis=-1) * 0.5 + 0.5


def save(name: str, array: np.ndarray) -> None:
    data = (np.clip(array, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(data, "L" if data.ndim == 2 else "RGB").save(TEXTURE_DIR / name, optimize=True)


def floor(size: int = 2048) -> None:
    """Waxed vinyl composition tile: four by four mottled tiles, alternating grain, fine seams."""
    rng = np.random.default_rng(7)
    tiles = 4
    px = size // tiles
    y, x = np.mgrid[0:size, 0:size]
    tile_x, tile_y = x // px, y // px
    in_x, in_y = x % px, y % px
    # Each tile carries the streaky fleck pattern of VCT, laid in a quarter-turned checkerboard.
    streak_a = noise(size, 30, 260, rng, anisotropy=0.22)
    streak_b = noise(size, 30, 260, rng, anisotropy=0.22).T
    fleck = np.where((tile_x + tile_y) % 2 == 0, streak_a, streak_b)
    speck = noise(size, 250, 700, rng)
    tone = rng.uniform(-0.012, 0.012, (tiles, tiles))[tile_y, tile_x]
    value = 0.80 + 0.075 * (fleck - 0.5) + 0.05 * (speck - 0.5) + tone
    seam = np.minimum(np.minimum(in_x, px - 1 - in_x), np.minimum(in_y, px - 1 - in_y))
    seam_mask = np.clip(1.0 - seam / 1.6, 0.0, 1.0)
    value = value * (1.0 - 0.30 * seam_mask)
    albedo = np.stack([value * 1.000, value * 0.985, value * 0.945], axis=-1)
    save("floor_vct_albedo.png", albedo)
    # Wax wear: glossy overall, duller in broad traffic-scuffed patches and in the seams.
    wear = noise(size, 1.5, 7, rng)
    scratches = noise(size, 60, 400, rng, anisotropy=0.08)
    rough = 0.16 + 0.14 * wear + 0.05 * (scratches - 0.5) + 0.35 * seam_mask
    save("floor_vct_roughness.png", rough)
    height = -1.0 * seam_mask + 0.05 * speck + 0.15 * noise(size, 2, 10, rng)
    save("floor_vct_normal.png", normal_from_height(height, 1.6))


def ceiling(size: int = 1024) -> None:
    """Fissured mineral-fibre ceiling tiles in a white T-bar grid (two by two tiles)."""
    rng = np.random.default_rng(11)
    px = size // 2
    y, x = np.mgrid[0:size, 0:size]
    edge = np.minimum(np.minimum(x % px, px - 1 - x % px), np.minimum(y % px, px - 1 - y % px))
    bar = edge < 0.012 / CEILING_TILE_M * px  # half of a 24 mm T-bar
    reveal = (~bar) & (edge < 0.018 / CEILING_TILE_M * px)
    pits = noise(size, 90, 330, rng)
    worms = noise(size, 40, 160, rng, anisotropy=0.35)
    fissure = np.clip((pits - 0.70) * 9.0, 0.0, 1.0) + np.clip((worms - 0.74) * 7.0, 0.0, 1.0)
    fissure = np.clip(fissure, 0.0, 1.0) * (~bar)
    value = 0.86 + 0.02 * (noise(size, 2, 12, rng) - 0.5) - 0.30 * fissure
    value = np.where(bar, 0.90, value)
    value = np.where(reveal, value * 0.72, value)
    save("ceiling_tile_albedo.png", np.stack([value, value * 0.995, value * 0.975], axis=-1))
    height = np.where(bar, 1.0, 0.0) - 0.8 * fissure + 0.08 * noise(size, 150, 500, rng)
    save("ceiling_tile_normal.png", normal_from_height(height, 2.2))


def epoxy(size: int = 1024) -> None:
    """Black epoxy-resin bench top: matt, faintly mottled, with the wipe marks every real one has."""
    rng = np.random.default_rng(23)
    mottling = noise(size, 3, 40, rng)
    grain = noise(size, 200, 520, rng)
    value = 0.028 + 0.012 * (mottling - 0.5) + 0.010 * (grain - 0.5)
    save("epoxy_albedo.png", np.stack([value, value, value * 1.04], axis=-1))
    wipes = noise(size, 2, 9, rng, anisotropy=0.3)
    smudge = noise(size, 4, 18, rng)
    rough = 0.34 + 0.16 * (wipes - 0.5) + 0.10 * (smudge - 0.5) + 0.05 * (grain - 0.5)
    save("epoxy_roughness.png", rough)
    save("epoxy_normal.png", normal_from_height(0.5 * grain + 0.5 * noise(size, 20, 90, rng), 0.35))


def wall(size: int = 1024) -> None:
    """Roller-applied eggshell paint: orange-peel relief and slightly uneven sheen."""
    rng = np.random.default_rng(31)
    peel = noise(size, 110, 330, rng)
    save("wall_paint_normal.png", normal_from_height(peel + 0.4 * noise(size, 6, 30, rng), 0.55))
    save("wall_paint_roughness.png", 0.50 + 0.10 * (noise(size, 2, 12, rng) - 0.5) + 0.06 * (peel - 0.5))


def main() -> None:
    TEXTURE_DIR.mkdir(parents=True, exist_ok=True)
    floor()
    ceiling()
    epoxy()
    wall()
    for path in sorted(TEXTURE_DIR.glob("*.png")):
        print(f"{path.name}: {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
