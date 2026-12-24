"""Step 8: 32 water tiles from every photo, with and without lighting correction.

    python scripts/08_tiles32.py

Tiles are 112 x 112 photo pixels (about 3.6 m) in a grid centred on the sample point; the 32
fully-water cells nearest to the point are used. The rest of the photo is not used: it is
land, or water that the lab sample says nothing about (points are only ~65 m apart). If
fewer than 32 cells fit within 20 m, half-overlapping cells fill the gap.

Three versions of the same tiles (see wq/lighting.py):
    raw     the JPG as it is
    light   the JPG with glint, exposure, white balance, sunlight and vignetting corrected
    ms      the calibrated multispectral bands (RedEdge, Red, Green) with glint removed

Each photo is saved when done, so an interrupted run continues where it stopped.

Writes outputs/08_tiles/: photos/*.npz, tiles.npz, tiles_preview.png, tiles_per_photo.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wq import config                                                          # noqa: E402
from wq.features import capture_features                                       # noqa: E402
from wq.geometry import gsd_m                                                  # noqa: E402
from wq.labels import load_full_labels                                         # noqa: E402
from wq.lighting import (MS_TILE_BANDS, correct_photo_tile, deglint_bands, fit_radial,  # noqa: E402
                         pooled_median, shot_reference, to_uint8)
from wq.metadata import build_inventory, captures_table                        # noqa: E402

TILE_PX = 112
MAX_RADIUS_M = 20.0
MIN_WATER = 0.95
VERSIONS = ("raw", "light", "ms")


def grid_tiles(mask: np.ndarray, col: float, row: float, gsd: float, n: int) -> list[tuple[int, int, bool]]:
    """Top-left corners (row, col, overlaps) of up to n water cells, nearest to the point first."""
    H, W = mask.shape
    reach = int(MAX_RADIUS_M / gsd // TILE_PX) + 1

    def cells(offset):
        found = []
        for i in range(-reach, reach + 1):
            for j in range(-reach, reach + 1):
                r = int(round(row + (i + offset[0]) * TILE_PX - TILE_PX / 2))
                c = int(round(col + (j + offset[1]) * TILE_PX - TILE_PX / 2))
                d = np.hypot(r + TILE_PX / 2 - row, c + TILE_PX / 2 - col) * gsd
                if d <= MAX_RADIUS_M and r >= 0 and c >= 0 and r + TILE_PX <= H and c + TILE_PX <= W \
                        and mask[r: r + TILE_PX, c: c + TILE_PX].mean() >= MIN_WATER:
                    found.append((d, r, c))
        return sorted(found)

    picked = [(r, c, False) for _, r, c in cells((0, 0))[:n]]
    if len(picked) < n:
        extra = sorted(cells((0.5, 0.5)) + cells((0, 0.5)) + cells((0.5, 0)))
        picked += [(r, c, True) for _, r, c in extra[: n - len(picked)]]
    return picked


def ms_crop(bands: dict, row: float, col: float, size: float) -> np.ndarray:
    """Cut the same ground square from the MS bands and resize it to TILE_PX."""
    h = size / 2
    r0, c0 = int(round(row - h)), int(round(col - h))
    k = int(round(size))
    out = []
    for b in MS_TILE_BANDS:
        H, W = bands[b].shape
        a = bands[b][max(r0, 0): min(r0 + k, H), max(c0, 0): min(c0 + k, W)]
        a = np.where(np.isfinite(a), a, np.nanmedian(a) if np.isfinite(a).any() else np.nan)
        out.append(np.asarray(Image.fromarray(a.astype(np.float32)).resize((TILE_PX, TILE_PX), Image.BILINEAR)))
    return np.stack(out, -1)


def process_photo(paths, metas, lat, lon, n_tiles):
    f, layers = capture_features(paths, metas, lat, lon, return_layers=True)
    if not f["point_on_water"]:
        return None
    mr, mg = metas["RGB"], metas["G"]
    g, ratio = gsd_m(mr), gsd_m(mr) / gsd_m(mg)
    pc, pr = layers["rgb_point"]
    cells = grid_tiles(layers["rgb_mask"], pc, pr, g, n_tiles)
    if not cells:
        return None
    ref = shot_reference(layers, mr, mg, ratio)
    bands = deglint_bands(layers["refl"], layers["mask"])
    raw, ms, rad, dist = [], [], [], []
    for r, c, _ in cells:
        raw.append(layers["rgb"][r: r + TILE_PX, c: c + TILE_PX])
        dy, dx = r + TILE_PX / 2 - mr["cy"], c + TILE_PX / 2 - mr["cx"]
        ms.append(ms_crop(bands, mg["cy"] + dy * ratio, mg["cx"] + dx * ratio, TILE_PX * ratio))
        rad.append(np.hypot(dy, dx) / np.hypot(mr["cy"], mr["cx"]))
        dist.append(np.hypot(r + TILE_PX / 2 - pr, c + TILE_PX / 2 - pc) * g)
    return {"raw": np.stack(raw), "ms": np.stack(ms).astype(np.float32), "radius": np.array(rad),
            "dist_m": np.array(dist), "overlap": np.array([o for *_, o in cells]), **ref}


def preview(data: dict, png: Path, per_version: int = 3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pids = np.unique(data["point_id"])
    fig, axes = plt.subplots(len(pids), 3 * per_version, figsize=(3 * per_version, len(pids)), squeeze=False)
    for i, p in enumerate(pids):
        idx = np.flatnonzero(data["point_id"] == p)
        idx = idx[np.linspace(0, len(idx) - 1, per_version).astype(int)]
        for v, name in enumerate(VERSIONS):
            for j in range(per_version):
                ax = axes[i, v * per_version + j]
                ax.imshow(data[name][idx[j]]); ax.set_xticks([]); ax.set_yticks([])
                if i == 0 and j == 1:
                    ax.set_title(name, fontsize=9)
                if v == 0 and j == 0:
                    ax.set_ylabel(f"W{p}", fontsize=8)
    fig.tight_layout(pad=0.3); fig.savefig(png, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=None,
                    help="data folder (default: WQ_DATA_ROOT or ../WaterQuality next to the repo)")
    ap.add_argument("--out", type=Path, default=config.OUTPUTS / "08_tiles")
    ap.add_argument("--tiles-per-photo", type=int, default=32)
    ap.add_argument("--rebuild", action="store_true", help="redo photos that are already saved")
    args = ap.parse_args()
    root = config.find_data_root(args.data_root)
    print(f"Data folder: {root}")
    photos = args.out / "photos"
    photos.mkdir(parents=True, exist_ok=True)

    inv = build_inventory(root / config.JULY_DIR)
    cap = captures_table(inv)
    cap = cap[cap["complete"]]
    lab, _ = load_full_labels(root / config.LABELS_FULL)
    pos = lab.set_index("point_id")[["lat", "lon"]]
    meta_by_path = inv.set_index("path").to_dict("index")

    files, t0 = [], time.time()
    for i, (_, c) in enumerate(cap.iterrows(), 1):
        pid, idx = int(c["point_id"]), int(c["capture_idx"])
        f = photos / f"W{pid:02d}_{idx:04d}_{args.tiles_per_photo}.npz"
        if args.rebuild or not f.exists():
            paths = {k: c[k] for k in ["G", "R", "RE", "NIR", "RGB"]}
            metas = {k: meta_by_path[p] for k, p in paths.items()}
            try:
                d = process_photo(paths, metas, *pos.loc[pid], args.tiles_per_photo)
            except Exception as e:                       # one bad photo must not stop the run
                print(f"[{i}/{len(cap)}] W{pid} {idx}: FAILED, skipped: {type(e).__name__}: {e}")
                continue
            d = d or {"raw": np.zeros((0, TILE_PX, TILE_PX, 3), np.uint8)}
            tmp = f.with_suffix(".tmp.npz")
            np.savez(tmp, point_id=pid, capture_idx=idx, **d)
            tmp.replace(f)
        with np.load(f) as d:
            n = len(d["raw"])
        print(f"[{i}/{len(cap)}] W{pid} {idx}: {n} tiles  {time.time() - t0:.0f}s")
        if n:
            files.append(f)
    if not files:
        sys.exit("No tiles were made: no photo has its sample point on water.")

    D = []
    for f in files:
        with np.load(f) as z:
            D.append({k: z[k] for k in z.files})
    radial = fit_radial(np.stack([d["radial_profile"] for d in D]))
    light = [np.stack([correct_photo_tile(t, d["gain"], float(d["glint_limit"]), r, radial)
                       for t, r in zip(d["raw"], d["radius"])]) for d in D]
    data = {"raw": np.concatenate([d["raw"] for d in D])}
    for name, tiles in (("light", light), ("ms", [d["ms"] for d in D])):
        med = pooled_median(tiles)
        data[name] = np.concatenate([to_uint8(t, med) for t in tiles])
    n = [len(d["raw"]) for d in D]
    data |= {"point_id": np.repeat([int(d["point_id"]) for d in D], n),
             "capture_idx": np.repeat([int(d["capture_idx"]) for d in D], n),
             "dist_m": np.concatenate([d["dist_m"] for d in D])}
    np.savez(args.out / "tiles.npz", **data)
    table = pd.DataFrame({"point_id": [int(d["point_id"]) for d in D], "capture_idx": [int(d["capture_idx"]) for d in D],
                          "tiles": n, "overlapping": [int(d["overlap"].sum()) for d in D],
                          "farthest_m": [d["dist_m"].max() for d in D],
                          "gain_red": [d["gain"][0] for d in D], "gain_green": [d["gain"][1] for d in D]})
    table.to_csv(args.out / "tiles_per_photo.csv", index=False)
    preview(data, args.out / "tiles_preview.png")
    print(f"\n{len(data['raw'])} tiles from {len(D)} photos of {table['point_id'].nunique()} points; "
          f"{(table['tiles'] == args.tiles_per_photo).sum()} photos have the full {args.tiles_per_photo}; "
          f"{int(table['overlapping'].sum())} tiles overlap others.")
    print(f"Photo brightness gain varied {table['gain_green'].max() / table['gain_green'].min():.2f}x between shots.")
    edge = 1 + radial.sum()
    print(f"Fitted brightness correction at the photo corner: {edge:.2f}x")
    print(f"Check {args.out / 'tiles_preview.png'}, then run scripts/09_embed_many.py")


if __name__ == "__main__":
    main()
