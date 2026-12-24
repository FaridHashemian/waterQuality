"""Lighting correction for the photo tiles, and calibrated tiles from the multispectral bands.

What was already corrected: the 4 multispectral bands (radiometry.py: black level,
vignetting, gain, exposure, sunlight sensor). What was not: the RGB JPG, which has automatic
exposure and white balance and carries no gain or vignetting data in its metadata.

"light" tiles (corrected JPG)
  1. undo the JPG gamma, so pixel values are proportional to light
  2. replace glint pixels by the typical colour of the tile
  3. tie each shot to its calibrated bands: one gain per colour so that the water in the JPG
     matches the water in the calibrated R and G bands. This removes exposure, white balance
     and sunlight differences between shots in one step. Blue has no matching band and
     uses the green gain.
  4. remove the JPG's darkening away from the centre, measured against the G band (whose
     vignetting is already corrected) and pooled over all shots

"ms" tiles (calibrated bands shown as red = RedEdge, green = Red, blue = Green)
  Sun glint is removed with the near-infrared band (Hedley et al. 2005): each band is
  regressed on NIR over the shot's water, and the part explained by NIR above its
  darkest level is subtracted. Very turbid water also reflects NIR, so some real signal
  can go with it.

No step uses a lab value.
"""
from __future__ import annotations

import numpy as np

GLINT_MAD = 4.0
MS_TILE_BANDS = ("RE", "R", "G")
N_RADIUS_BINS = 12
MID_GREY, CONTRAST = 0.22, 2.0


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb8(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    y = np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)
    return np.round(y * 255).astype(np.uint8)


def shot_reference(layers: dict, rgb_meta: dict, ms_meta: dict, gsd_ratio: float, step: int = 8) -> dict:
    """Per-shot numbers needed for the correction, measured on all water in the shot.

    gsd_ratio = RGB ground pixel size / MS ground pixel size.
    """
    rgb, mask = layers["rgb"][::step, ::step], layers["rgb_mask"][::step, ::step]
    rows, cols = np.nonzero(mask)
    lin = srgb_to_linear(rgb[rows, cols])
    r_full, c_full = rows * step, cols * step
    ry, rx = r_full - rgb_meta["cy"], c_full - rgb_meta["cx"]
    G, R = layers["refl"]["G"], layers["refl"]["R"]
    my = np.clip(np.round(ms_meta["cy"] + ry * gsd_ratio).astype(int), 0, G.shape[0] - 1)
    mx = np.clip(np.round(ms_meta["cx"] + rx * gsd_ratio).astype(int), 0, G.shape[1] - 1)
    g_ms, r_ms = G[my, mx], R[my, mx]
    lum = lin.mean(1)
    med = np.median(lum)
    glint_limit = med + GLINT_MAD * 1.4826 * np.median(np.abs(lum - med)) + 1e-4
    ok = np.isfinite(g_ms) & np.isfinite(r_ms) & (g_ms > 0) & (lum < glint_limit) & (lin[:, 1] > 0)
    gain_g = np.median(g_ms[ok]) / np.median(lin[ok, 1])
    gain_r = np.median(r_ms[ok]) / max(np.median(lin[ok, 0]), 1e-6)

    # calibrated G / photo G against distance from the photo centre, 1 = shot median
    rad = np.hypot(ry, rx)[ok] / np.hypot(rgb_meta["cy"], rgb_meta["cx"])
    ratio = g_ms[ok] / lin[ok, 1] / gain_g
    b = np.minimum((rad * N_RADIUS_BINS).astype(int), N_RADIUS_BINS - 1)
    prof = np.array([np.median(ratio[b == i]) if (b == i).sum() >= 200 else np.nan
                     for i in range(N_RADIUS_BINS)], np.float32)
    return {"gain": np.array([gain_r, gain_g, gain_g], np.float32),
            "glint_limit": np.float32(glint_limit), "radial_profile": prof}


def fit_radial(profiles: np.ndarray) -> np.ndarray:
    """Pool the shots' profiles and fit 1 + a r^2 + b r^4. Returns [a, b]."""
    r = (np.arange(N_RADIUS_BINS) + 0.5) / N_RADIUS_BINS
    s, k = np.nonzero(np.isfinite(profiles))
    if len(s) < 8 or len(np.unique(k)) < 3:
        return np.zeros(2)
    # each shot has its own level c_s, so shots covering different radii can be pooled:
    # profile = c_s + a r^2 + b r^4, fitted with small shrinkage on a and b
    n = len(profiles)
    A = np.zeros((len(s) + 2, n + 2))
    A[np.arange(len(s)), s] = 1
    A[: len(s), n], A[: len(s), n + 1] = r[k] ** 2, r[k] ** 4
    A[-2, n] = A[-1, n + 1] = 0.1
    sol = np.linalg.lstsq(A, np.concatenate([profiles[s, k], [0, 0]]), rcond=None)[0]
    return sol[n:] / np.median(sol[np.unique(s)])


def correct_photo_tile(tile: np.ndarray, gain, glint_limit: float, radius: float, radial) -> np.ndarray:
    """uint8 JPG tile -> light-corrected linear tile (float32, reflectance-like scale)."""
    lin = srgb_to_linear(tile)
    glint = lin.mean(-1) > glint_limit
    if glint.any() and not glint.all():
        lin[glint] = np.median(lin[~glint], axis=0)
    factor = 1 + radial[0] * radius ** 2 + radial[1] * radius ** 4
    return lin * np.asarray(gain, np.float32) * np.float32(np.clip(factor, 0.5, 2.0))


def deglint_bands(refl: dict, mask: np.ndarray) -> dict:
    """Hedley glint removal over the shot's water. Saturated pixels stay NaN."""
    nir = refl["NIR"]
    sub = np.zeros_like(mask)
    sub[::4, ::4] = mask[::4, ::4]
    out = {}
    for b in MS_TILE_BANDS:
        ok = sub & np.isfinite(nir) & np.isfinite(refl[b])
        x, y = nir[ok], refl[b][ok]
        if len(x) < 500:
            out[b] = refl[b]
            continue
        lo, hi = np.percentile(x, [2, 99.5])
        keep = x <= hi
        slope = max(0.0, float(np.cov(x[keep], y[keep])[0, 1] / (np.var(x[keep]) + 1e-20)))
        out[b] = refl[b] - slope * np.clip(nir - lo, 0, None)
    return out


def pooled_median(tiles: list[np.ndarray]) -> np.ndarray:
    """Typical value of each colour over ALL tiles, the one reference used to display them."""
    return np.median(np.concatenate([np.asarray(t)[..., ::7, ::7, :].reshape(-1, 3) for t in tiles]), axis=0)


def to_uint8(tile: np.ndarray, median: np.ndarray) -> np.ndarray:
    """Reflectance-like tile -> 8-bit picture on one shared scale.

    The pooled median becomes mid grey and differences from it are doubled. Water varies
    little, so some extra contrast helps the networks; more than this mostly adds noise.
    """
    return linear_to_srgb8(MID_GREY * (1 + CONTRAST * (tile / median - 1)))
