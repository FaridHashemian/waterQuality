"""Cut RGB image tiles around each sample point, for the deep-learning models.

A tile is TILE_PX x TILE_PX native RGB pixels (224 px x 3.2 cm = about 7 m).
Tile centres are drawn at random from water pixels within TILE_RADIUS_M of the
sample point, and a tile is kept only if at least MIN_WATER_FRAC of it is water,
so the models see the water near the sampling spot, not banks or the dock.
Every tile keeps its point_id, so validation can be grouped by point.
"""
from __future__ import annotations

import numpy as np

from .geometry import gsd_m

TILE_PX = 224
TILE_RADIUS_M = 10.0
TILES_PER_CAPTURE = 8
MIN_WATER_FRAC = 0.9
MAX_TRIES = 400


def sample_tiles(layers: dict, rgb_meta: dict, n: int = TILES_PER_CAPTURE,
                 seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return (tiles uint8 [k, TILE_PX, TILE_PX, 3], distance of each tile centre to the point in m)."""
    rgb, mask = layers.get("rgb"), layers.get("rgb_mask")
    if rgb is None or mask is None:
        return np.zeros((0, TILE_PX, TILE_PX, 3), np.uint8), np.zeros(0)
    pc, pr = layers["rgb_point"]
    g = gsd_m(rgb_meta)
    rad_px = TILE_RADIUS_M / g
    H, W = mask.shape
    h = TILE_PX // 2
    rng = np.random.default_rng(seed)
    tiles, dists = [], []
    for _ in range(MAX_TRIES):
        if len(tiles) >= n:
            break
        ang, rr = rng.uniform(0, 2 * np.pi), rad_px * np.sqrt(rng.uniform())
        c, r = int(pc + rr * np.cos(ang)), int(pr + rr * np.sin(ang))
        if not (h <= r < H - h and h <= c < W - h):
            continue
        win = mask[r - h: r + h, c - h: c + h]
        if win.mean() < MIN_WATER_FRAC:
            continue
        tiles.append(rgb[r - h: r + h, c - h: c + h].copy())
        dists.append(rr * g)
    if not tiles:
        return np.zeros((0, TILE_PX, TILE_PX, 3), np.uint8), np.zeros(0)
    return np.stack(tiles), np.array(dists)
