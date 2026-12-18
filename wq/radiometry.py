"""Turn raw multispectral DN into a DLS-normalised reflectance estimate.

Follows the steps in DJI's Mavic 3M image processing guide:
  1. subtract the black level (3200) and scale to 0..1
  2. undo vignetting with the per-band polynomial in XMP
  3. divide by sensor gain x exposure time, so shots taken at different settings agree
  4. multiply by SensorGainAdjustment (pCam) and divide by the sunlight-sensor Irradiance

Without a reflectance-panel image the absolute scale is not verified, so call the
result "reflectance estimate". It is what makes shots comparable to each other;
raw DN is not, because gain, exposure and sunlight change from shot to shot.
"""
from __future__ import annotations

import numpy as np
import tifffile

from .config import SATURATED_DN


def _floats(s: str) -> np.ndarray:
    return np.array([float(v) for v in str(s).replace(" ", "").split(",") if v != ""])


def vignetting_factor(shape: tuple[int, int], coeffs: str, center: str) -> np.ndarray:
    """1 + k0 r + k1 r^2 + ... + k5 r^6, r = pixel distance to the vignetting centre."""
    k = _floats(coeffs)
    cx, cy = _floats(center)[:2]
    yy, xx = np.indices(shape, dtype=np.float32)
    r = np.hypot(xx - cx, yy - cy)
    f = np.ones(shape, dtype=np.float32)
    for i, ki in enumerate(k):
        f += np.float32(ki) * r ** (i + 1)
    return f


def dn_to_reflectance(dn: np.ndarray, meta: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (reflectance float32 image, saturated-pixel mask). Saturated pixels -> NaN."""
    saturated = dn >= SATURATED_DN
    x = (dn.astype(np.float32) - meta["black_level"]) / 65535.0
    x = np.clip(x, 0, None)
    if meta.get("vignetting") and meta.get("vignetting_center"):
        x *= vignetting_factor(dn.shape, meta["vignetting"], meta["vignetting_center"])
    x /= meta["gain"] * (meta["exposure_us"] / 1e6)
    x *= meta.get("gain_adjust", 1.0)
    x /= meta["irradiance"]
    x[saturated] = np.nan
    return x, saturated


def load_band(path: str, meta: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read one MS TIF and return (raw DN, reflectance, saturated mask)."""
    dn = tifffile.imread(path)
    refl, sat = dn_to_reflectance(dn, meta)
    return dn, refl, sat
