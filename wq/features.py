"""Feature engineering for one capture (RGB + 4 MS bands) and one sample point.

Steps per capture:
  a. read the 4 MS bands and convert DN -> reflectance estimate (radiometry.py)
  b. align R, RE, NIR to G with a translation from phase correlation
  c. build a water mask from NDWI = (G - NIR) / (G + NIR), drop shadows, shrink it away from banks
  d. find the sample point's pixel (geometry.py)
  e. for windows of several radii around that pixel, take water pixels only and compute
     per-band statistics, band ratios / normalised-difference indices and texture
  f. the same for the RGB JPG (colour, chromaticity, HSV) in the same ground window
  g. add acquisition metadata (gain, exposure, irradiance, altitude, distance to point)
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

from .config import MS_BANDS
from .geometry import distance_m, gsd_m, latlon_to_pixel
from .radiometry import load_band

WINDOW_RADII_M = (2.5, 5.0, 10.0)
NDWI_THRESHOLD = 0.0         # water if NDWI > this; check quick-looks and tune
SHADOW_FRACTION = 0.7       # water darker than 0.7 x median water G = shadow
MASK_EROSION_M = 1.5         # drop pixels this close to the water edge (banks, mixed pixels)
MIN_WATER_PX = 30
MAX_BAND_SHIFT_PX = 200
MIN_ALIGN_QUALITY = 6.0  # below this the shift is not applied


# ---------------------------------------------------------------- alignment
def _log_gradient(a: np.ndarray) -> np.ndarray:
    """Edges of the log image. Water/land contrast flips sign between G and NIR, so
    raw intensities do not correlate across bands, but edge positions do."""
    a = np.log(np.nan_to_num(a, nan=0.0) + 1e-6)
    return np.hypot(ndimage.sobel(a, 0), ndimage.sobel(a, 1))


def phase_shift(ref: np.ndarray, img: np.ndarray, step: int = 2,
                max_shift: int = MAX_BAND_SHIFT_PX) -> tuple[int, int, float]:
    """Integer (dy, dx) that moves img onto ref, plus a peak quality score.

    Phase correlation of log-gradient images on a 1/step downsample, searched only
    within +-max_shift pixels (the M3M bands are offset by tens of pixels).
    Quality = peak height / std of the search area; below ~6 treat as unreliable.
    """
    a = _log_gradient(ref[::step, ::step]); b = _log_gradient(img[::step, ::step])
    a = (a - a.mean()) / (a.std() + 1e-9); b = (b - b.mean()) / (b.std() + 1e-9)
    F = np.fft.fft2(a) * np.conj(np.fft.fft2(b))
    corr = np.fft.fftshift(np.fft.ifft2(F / (np.abs(F) + 1e-9)).real)
    cy, cx = np.array(corr.shape) // 2
    m = max_shift // step
    sub = corr[cy - m: cy + m + 1, cx - m: cx + m + 1]
    dy, dx = np.unravel_index(np.argmax(sub), sub.shape)
    quality = float(sub.max() / (sub.std() + 1e-12))
    return int((dy - m) * step), int((dx - m) * step), quality


def shift_image(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.full_like(img, np.nan)
    H, W = img.shape
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[yd, xd] = img[ys, xs]
    return out


# ---------------------------------------------------------------- masks/windows
def water_mask(g: np.ndarray, nir: np.ndarray, gsd: float) -> tuple[np.ndarray, np.ndarray]:
    ndwi = (g - nir) / (g + nir + 1e-9)
    mask = np.nan_to_num(ndwi, nan=-1) > NDWI_THRESHOLD
    # tree shadows also have low NIR, so they pass NDWI; drop pixels much darker
    # than typical water in G
    if mask.any():
        g_water = np.nanmedian(g[mask])
        mask &= np.nan_to_num(g, nan=0) > SHADOW_FRACTION * g_water
    it = max(1, int(round(MASK_EROSION_M / gsd)))
    small = ndimage.binary_erosion(mask[::4, ::4], iterations=max(1, it // 4))
    small = ndimage.binary_opening(small, iterations=1)
    mask = np.kron(small, np.ones((4, 4), bool))[: mask.shape[0], : mask.shape[1]]
    return mask, ndwi


def disk(shape, col: float, row: float, radius_px: float) -> np.ndarray:
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return (xx - col) ** 2 + (yy - row) ** 2 <= radius_px ** 2


def _nd(a, b):
    return (a - b) / (a + b) if np.isfinite(a + b) and (a + b) != 0 else np.nan


def band_features(bands: dict[str, np.ndarray], sel: np.ndarray, prefix: str) -> dict:
    f: dict = {f"{prefix}_n_px": int(sel.sum())}
    med = {}
    for b, img in bands.items():
        v = img[sel]
        v = v[np.isfinite(v)]
        if len(v) < MIN_WATER_PX:
            med[b] = np.nan
            continue
        p10, p25, p50, p75, p90 = np.percentile(v, [10, 25, 50, 75, 90])
        med[b] = p50
        f.update({f"{prefix}_{b}_mean": v.mean(), f"{prefix}_{b}_median": p50,
                  f"{prefix}_{b}_std": v.std(), f"{prefix}_{b}_p10": p10, f"{prefix}_{b}_p90": p90,
                  f"{prefix}_{b}_iqr": p75 - p25, f"{prefix}_{b}_cv": v.std() / (v.mean() + 1e-12)})
    G, R, RE, NIR = (med.get(k, np.nan) for k in MS_BANDS)
    f.update({
        f"{prefix}_R_over_G": R / G if G else np.nan,           # turbidity / sediment proxy
        f"{prefix}_RE_over_R": RE / R if R else np.nan,
        f"{prefix}_NIR_over_R": NIR / R if R else np.nan,       # high-sediment proxy
        f"{prefix}_NDTI": _nd(R, G),                            # normalised difference turbidity
        f"{prefix}_NDCI": _nd(RE, R),                           # chlorophyll-a proxy
        f"{prefix}_NDVI": _nd(NIR, R),                          # vegetation / floating matter
        f"{prefix}_NDWI": _nd(G, NIR),
        f"{prefix}_NDRE": _nd(NIR, RE),
        f"{prefix}_brightness": np.nanmean([G, R, RE, NIR]),
    })
    return f


def rgb_features(rgb: np.ndarray, sel: np.ndarray, prefix: str) -> dict:
    px = rgb[sel].astype(np.float32)
    if len(px) < MIN_WATER_PX:
        return {f"{prefix}_n_px": int(len(px))}
    v = px.max(axis=1)
    keep = v < np.percentile(v, 99)                 # drop the brightest 1% (sun glint)
    px = px[keep]
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    s = r + g + b + 1e-6
    hsv = np.asarray(Image.fromarray(px.reshape(-1, 1, 3).astype(np.uint8)).convert("HSV"),
                     dtype=np.float32).reshape(-1, 3)
    return {f"{prefix}_n_px": int(len(px)),
            f"{prefix}_r_mean": r.mean(), f"{prefix}_g_mean": g.mean(), f"{prefix}_b_mean": b.mean(),
            f"{prefix}_r_std": r.std(), f"{prefix}_g_std": g.std(), f"{prefix}_b_std": b.std(),
            f"{prefix}_chroma_r": (r / s).mean(), f"{prefix}_chroma_g": (g / s).mean(),
            f"{prefix}_chroma_b": (b / s).mean(),
            f"{prefix}_hue_mean": hsv[:, 0].mean(), f"{prefix}_sat_mean": hsv[:, 1].mean(),
            f"{prefix}_val_mean": hsv[:, 2].mean(),
            f"{prefix}_r_over_g": r.mean() / (g.mean() + 1e-6), f"{prefix}_b_over_g": b.mean() / (g.mean() + 1e-6)}


# ---------------------------------------------------------------- one capture
def capture_features(paths: dict[str, str], metas: dict[str, dict], point_lat: float,
                     point_lon: float, return_layers: bool = False):
    """Features for one capture. paths/metas keyed by 'G','R','RE','NIR','RGB'."""
    refl, sat_frac = {}, {}
    for b in MS_BANDS:
        _, r, sat = load_band(paths[b], metas[b])
        refl[b], sat_frac[b] = r, float(sat.mean())

    shifts = {}
    for b in ("R", "RE", "NIR"):                      # b. align to G
        dy, dx, q = phase_shift(refl["G"], refl[b])
        if q < MIN_ALIGN_QUALITY:
            dy, dx = 0, 0
        shifts[b] = (dy, dx, q)
        refl[b] = shift_image(refl[b], dy, dx)

    mg = metas["G"]
    gsd = gsd_m(mg)
    mask, ndwi = water_mask(refl["G"], refl["NIR"], gsd)            # c.
    col, row = latlon_to_pixel(point_lat, point_lon, mg)            # d.
    H, W = mask.shape
    inside = 0 <= col < W and 0 <= row < H

    f = {"gsd_m": gsd, "point_col": col, "point_row": row, "point_in_image": inside,
         "point_on_water": bool(inside and mask[int(row), int(col)]),
         "dist_drone_to_point_m": distance_m(mg["lat"], mg["lon"], point_lat, point_lon),
         "water_frac_image": float(mask.mean()), "alt_rel_m": mg["alt_rel_m"],
         "utc": mg.get("utc")}
    for b in MS_BANDS:                                              # g.
        m = metas[b]
        f.update({f"meta_{b}_gain": m["gain"], f"meta_{b}_exposure_us": m["exposure_us"],
                  f"meta_{b}_irradiance": m["irradiance"], f"sat_frac_{b}": sat_frac[b]})
    for b, (dy, dx, q) in shifts.items():
        f[f"shift_{b}_dy"], f[f"shift_{b}_dx"], f[f"shift_{b}_quality"] = dy, dx, q

    f.update(band_features(refl, mask, "img"))                      # whole-image water
    for rad in WINDOW_RADII_M:                                      # e.
        sel = mask & disk(mask.shape, col, row, rad / gsd) if inside else np.zeros_like(mask)
        f.update(band_features(refl, sel, f"w{rad:g}m"))

    rgb = rmask = None
    rc = rr = np.nan
    if "RGB" in paths and paths["RGB"] and inside:                  # f.
        mr = metas["RGB"]
        rgb = np.asarray(Image.open(paths["RGB"]).convert("RGB"))
        rc, rr = latlon_to_pixel(point_lat, point_lon, mr)
        # MS water mask resampled onto the RGB grid. The RGB camera has a wider view
        # and a finer GSD, so map through ground metres from each optical centre.
        k = gsd_m(mr) / gsd
        yy = np.round(mg["cy"] + (np.arange(rgb.shape[0]) - mr["cy"]) * k).astype(int)
        xx = np.round(mg["cx"] + (np.arange(rgb.shape[1]) - mr["cx"]) * k).astype(int)
        vy, vx = (yy >= 0) & (yy < H), (xx >= 0) & (xx < W)
        rmask = mask[np.ix_(np.clip(yy, 0, H - 1), np.clip(xx, 0, W - 1))]
        rmask &= np.outer(vy, vx)                    # outside the MS footprint = unknown
        for rad in WINDOW_RADII_M:
            sel = rmask & disk(rmask.shape, rc, rr, rad / gsd_m(mr))
            f.update(rgb_features(rgb, sel, f"rgb_w{rad:g}m"))

    if return_layers:
        return f, {"refl": refl, "mask": mask, "ndwi": ndwi,
                   "rgb": rgb, "rgb_mask": rmask, "rgb_point": (rc, rr)}
    return f


# ---------------------------------------------------------------- quick-look
def save_quicklook(layers: dict, f: dict, out_png, title: str = "") -> None:
    """False-colour (NIR, R, G) image with the water mask edge, the sample point and
    the feature windows drawn on it. Use it to check the point lands on the right spot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    refl = layers["refl"]
    rgb = np.dstack([refl["NIR"], refl["R"], refl["G"]])[::4, ::4]
    lo, hi = np.nanpercentile(rgb, [2, 98])
    rgb = np.clip((np.nan_to_num(rgb) - lo) / (hi - lo + 1e-12), 0, 1)
    fig, ax = plt.subplots(figsize=(8, 6), dpi=110)
    ax.imshow(rgb)
    ax.contour(layers["mask"][::4, ::4], levels=[0.5], colors="cyan", linewidths=0.6)
    if f["point_in_image"]:
        c, r = f["point_col"] / 4, f["point_row"] / 4
        for rad in WINDOW_RADII_M:
            ax.add_patch(plt.Circle((c, r), rad / f["gsd_m"] / 4, fill=False, color="yellow", lw=0.8))
        ax.plot(c, r, "r+", ms=10)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
