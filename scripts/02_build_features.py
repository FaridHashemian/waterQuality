"""Step 2: engineer features from every capture and summarise them per sample point.

Usage (from the repo folder, with the wq environment active):
    python scripts/02_build_features.py --quicklook

Writes to outputs/02_features/ :
    features_by_capture.csv  one row per capture (~70 rows, ~230 features)
    features_by_point.csv    one row per point: median over captures + lab labels
    feature_label_corr.csv   Spearman correlation of every point feature with each target
    feature_dictionary.csv   what each feature column means
    quicklook/*.png          false-colour image with water mask, point and windows
    top_features.png         scatter of the strongest features against each target

With 15 points, correlations are exploratory only: |rho| must be above ~0.51 to
reach p < 0.05 for a single test, and we test hundreds of features.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wq import config                                         # noqa: E402
from wq.features import capture_features, save_quicklook      # noqa: E402
from wq.labels import load_average_labels, load_full_labels   # noqa: E402
from wq.metadata import build_inventory, captures_table       # noqa: E402

DICTIONARY = [
    ("img_*", "statistic over all water pixels in the whole MS frame"),
    ("w{r}m_*", "statistic over water pixels within r metres of the sample point"),
    ("*_{band}_mean/median/std/p10/p90/iqr/cv", "per-band reflectance-estimate statistics (cv = std/mean, texture)"),
    ("*_R_over_G", "red/green ratio of medians; rises with suspended sediment (turbidity)"),
    ("*_NDTI", "(R-G)/(R+G), normalised difference turbidity index"),
    ("*_NDCI", "(RE-R)/(RE+R), normalised difference chlorophyll index"),
    ("*_NDVI", "(NIR-R)/(NIR+R); floating vegetation / algae, or bottom/shore contamination"),
    ("*_NDWI", "(G-NIR)/(G+NIR); water index, also used to build the water mask"),
    ("*_NDRE", "(NIR-RE)/(NIR+RE)"),
    ("*_NIR_over_R, *_RE_over_R", "band ratios; NIR/R grows at high sediment loads"),
    ("*_brightness", "mean of the four band medians"),
    ("rgb_w{r}m_*", "RGB JPG colour stats in the same ground window (0-255 scale, brightest 1% dropped)"),
    ("meta_{band}_gain/exposure_us/irradiance", "camera settings and sunlight sensor; for QC, not for prediction"),
    ("sat_frac_{band}", "fraction of saturated pixels in the band image"),
    ("shift_{band}_dy/dx/quality", "pixel shift applied to align the band to G and its reliability"),
    ("point_col/row, point_in_image, point_on_water", "where the sample point falls in the frame"),
    ("dist_drone_to_point_m", "ground distance from the image centre to the sample point"),
    ("water_frac_image", "fraction of the frame classified as water"),
    ("n_captures", "number of captures that had the point on water (point table only)"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=None,
                    help="data folder (default: WQ_DATA_ROOT or ../WaterQuality next to the repo)")
    ap.add_argument("--out", type=Path, default=config.OUTPUTS / "02_features")
    ap.add_argument("--quicklook", action="store_true", help="save a check image per capture")
    ap.add_argument("--limit", type=int, default=0, help="process only N captures (testing)")
    args = ap.parse_args()
    args.data_root = config.find_data_root(args.data_root)
    print(f"Data folder: {args.data_root}")
    out = args.out
    (out / "quicklook").mkdir(parents=True, exist_ok=True)
    july = args.data_root / config.JULY_DIR

    inv = build_inventory(july)
    cap = captures_table(inv)
    cap = cap[cap["complete"]]
    if args.limit:
        cap = cap.head(args.limit)
    lab, _ = load_full_labels(args.data_root / config.LABELS_FULL)
    avg = load_average_labels(args.data_root / config.LABELS_AVG)
    pos = lab.set_index("point_id")[["lat", "lon"]]
    meta_by_path = inv.set_index("path").to_dict("index")

    rows = []
    t0 = time.time()
    for i, (_, c) in enumerate(cap.iterrows(), 1):
        pid = int(c["point_id"])
        kinds = ["G", "R", "RE", "NIR", "RGB"]
        paths = {k: c[k] for k in kinds}
        metas = {k: meta_by_path[c[k]] for k in kinds}
        lat, lon = pos.loc[pid, "lat"], pos.loc[pid, "lon"]
        try:
            f, layers = capture_features(paths, metas, lat, lon, return_layers=True)
        except Exception as e:                       # keep going, record the failure
            print(f"  ! point {pid} capture {c['capture_idx']}: {e}")
            rows.append({"point_id": pid, "capture_idx": c["capture_idx"], "error": str(e)})
            continue
        rows.append({"point_id": pid, "capture_idx": c["capture_idx"], **f})
        if args.quicklook:
            save_quicklook(layers, f, out / "quicklook" / f"W{pid:02d}_{c['capture_idx']:04d}.png",
                           f"W{pid} capture {c['capture_idx']}  point_on_water={f['point_on_water']}")
        print(f"[{i}/{len(cap)}] W{pid} {c['capture_idx']}  on_water={f['point_on_water']}  "
              f"{time.time() - t0:.0f}s")

    by_cap = pd.DataFrame(rows)
    by_cap.to_csv(out / "features_by_capture.csv", index=False)

    # ---------------- per point: median over captures where the point is on water
    ok = by_cap[by_cap.get("point_on_water", False) == True]   # noqa: E712
    num = ok.select_dtypes("number").drop(columns=["capture_idx"])
    by_point = num.groupby("point_id").median()
    by_point.insert(0, "n_captures", ok.groupby("point_id").size())
    by_point = by_point.join(avg.set_index("point_id"))
    for t in config.TARGETS:
        by_point[f"{t}_censored"] = lab.set_index("point_id")[f"{t}_censored"]
    by_point.to_csv(out / "features_by_point.csv")
    missing = sorted(set(avg["point_id"]) - set(by_point.index))
    if missing:
        print(f"Points with no usable capture (point not on water in any frame): {missing}")

    pd.DataFrame(DICTIONARY, columns=["column pattern", "meaning"]).to_csv(
        out / "feature_dictionary.csv", index=False)

    # ---------------- exploratory correlation with labels
    feat_cols = [c for c in by_point.columns
                 if c.startswith(("img_", "w", "rgb_")) and by_point[c].notna().sum() >= 10]
    corr = pd.DataFrame({t: by_point[feat_cols].corrwith(by_point[t], method="spearman")
                         for t in config.TARGETS})
    corr.to_csv(out / "feature_label_corr.csv")

    if corr.dropna(how="all").shape[0] < 3:
        print("Too few points with features to rank them; check the quick-looks.")
        return
    fig, axes = plt.subplots(len(config.TARGETS), 3, figsize=(12, 10))
    for i, t in enumerate(config.TARGETS):
        top = corr[t].abs().sort_values(ascending=False).head(3).index
        for j, fc in enumerate(top):
            ax = axes[i, j]
            ax.scatter(by_point[fc], by_point[t], color="#1d3557")
            for pid, r in by_point.iterrows():
                ax.annotate(str(pid), (r[fc], r[t]), fontsize=7)
            ax.set(xlabel=fc, ylabel=t, title=f"rho = {corr.loc[fc, t]:.2f}")
    fig.suptitle("Strongest features per target (15 points, exploratory)")
    fig.tight_layout()
    fig.savefig(out / "top_features.png", dpi=130)
    plt.close(fig)

    print("\nTop 5 |Spearman rho| per target:")
    for t in config.TARGETS:
        print(f"  {t}: " + ", ".join(f"{k} {v:+.2f}" for k, v in
                                       corr[t].reindex(corr[t].abs().sort_values(ascending=False).index).head(5).items()))
    print(f"\nWrote {out.resolve()}")


if __name__ == "__main__":
    main()
