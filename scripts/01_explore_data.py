"""Step 1: how much data do we have, and how are labels, metadata and pixels distributed?

Usage (from the repo folder, with the wq environment active):
    python scripts/01_explore_data.py

Writes everything to outputs/01_explore/ :
    inventory_files.csv      one row per image file, with XMP metadata
    inventory_captures.csv   one row per capture (RGB + 4 MS bands)
    labels_points.csv        lab replicates, means, censoring, point GPS
    summary.md               the numbers in words
    *.png                    distribution plots
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wq import config                                        # noqa: E402
from wq.labels import SPEC_COLS, load_average_labels, load_full_labels  # noqa: E402
from wq.metadata import build_inventory, captures_table      # noqa: E402
from wq.radiometry import load_band                          # noqa: E402

BAND_COLORS = {"G": "#2a9d8f", "R": "#e76f51", "RE": "#9c6644", "NIR": "#6d597a"}


def savefig(fig, out: Path, name: str):
    fig.tight_layout()
    fig.savefig(out / name, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=None,
                    help="data folder (default: WQ_DATA_ROOT or ../WaterQuality next to the repo)")
    ap.add_argument("--out", type=Path, default=config.OUTPUTS / "01_explore")
    ap.add_argument("--pixel-captures", type=int, default=2,
                    help="captures per point to sample pixels from (pixel histograms)")
    args = ap.parse_args()
    args.data_root = config.find_data_root(args.data_root)
    print(f"Data folder: {args.data_root}")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    july = args.data_root / config.JULY_DIR
    lines = ["# Data exploration summary", ""]

    # ------------------------------------------------ 1. file inventory
    inv = build_inventory(july)
    inv.to_csv(out / "inventory_files.csv", index=False)
    cap = captures_table(inv)
    cap.to_csv(out / "inventory_captures.csv", index=False)
    per_point = cap.groupby("point_id").agg(captures=("capture_idx", "size"),
                                            complete=("complete", "sum"))
    lines += ["## 1. How many images",
              f"- Image files: **{len(inv)}** ({inv['size_mb'].sum() / 1e3:.2f} GB) "
              f"in {inv['point_id'].nunique()} point folders",
              f"- Files by type: {inv['kind'].value_counts().to_dict()}",
              f"- Captures (one trigger = RGB + 4 bands): **{len(cap)}**, complete: {int(cap['complete'].sum())}",
              f"- Captures with mismatched CaptureUUID: {int((cap.get('n_uuid', 1) > 1).sum())}",
              "", per_point.to_markdown(), ""]
    dup = cap.groupby("capture_idx")["point_id"].nunique()
    shared = dup[dup > 1]
    if len(shared):
        lines.append(f"- Captures that appear in more than one point folder: {list(shared.index)}")

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(per_point.index.astype(str), per_point["captures"], color="#457b9d")
    ax.set(xlabel="point", ylabel="captures", title="Captures per sample point")
    savefig(fig, out, "captures_per_point.png")

    # ------------------------------------------------ 2. acquisition metadata
    ms = inv[inv["kind"] != "RGB"]
    lines += ["## 2. Acquisition conditions",
              f"- UTC time span: {inv['utc'].min()} to {inv['utc'].max()}",
              f"- Height above take-off: {ms['alt_rel_m'].min():.1f} to {ms['alt_rel_m'].max():.1f} m",
              f"- RTK flags: {inv['rtk_flag'].value_counts().to_dict()}", ""]
    desc = ms.groupby("kind")[["gain", "exposure_us", "irradiance"]].agg(["min", "median", "max"])
    lines += ["Per-band gain, exposure (us) and sunlight-sensor irradiance:", "",
              desc.round(3).to_markdown(), ""]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for b, d in ms.groupby("kind"):
        d = d.sort_values("utc")
        for ax, col in zip(axes, ["gain", "exposure_us", "irradiance"]):
            ax.plot(d["utc"], d[col], ".", ms=3, label=b, color=BAND_COLORS.get(b))
    for ax, col in zip(axes, ["gain", "exposure_us", "irradiance (DLS)"]):
        ax.set_title(col); ax.tick_params(axis="x", rotation=45)
    axes[0].legend()
    savefig(fig, out, "acquisition_over_time.png")

    # ------------------------------------------------ 3. labels
    avg = load_average_labels(args.data_root / config.LABELS_AVG)
    lab, spectra = load_full_labels(args.data_root / config.LABELS_FULL)
    lab = lab.merge(avg.add_prefix("avgfile_").rename(columns={"avgfile_point_id": "point_id"}),
                    on="point_id", how="left")
    lab.to_csv(out / "labels_points.csv", index=False)
    lines += ["## 3. Labels (lab values per point)", "",
              avg.drop(columns="point_id").describe().round(2).to_markdown(), ""]
    for t in config.TARGETS:
        cens = lab.loc[lab[f"{t}_censored"] != "", ["point_id", f"{t}_rep1", f"{t}_rep2", f"{t}_censored"]]
        diff = (lab[f"{t}_mean"] - lab[f"avgfile_{t}"]).abs()
        lines += [f"- **{t}**: replicate |diff| median {lab[f'{t}_absdiff'].median():.2f}, "
                  f"max {lab[f'{t}_absdiff'].max():.2f} (point {int(lab.loc[lab[f'{t}_absdiff'].idxmax(), 'point_id'])}); "
                  f"censored at points {cens['point_id'].tolist() or 'none'}; "
                  f"points where my replicate mean differs from the average file by >0.05: "
                  f"{lab.loc[diff > 0.05, 'point_id'].tolist() or 'none'}"]
    corr = avg[config.TARGETS].corr(method="spearman")
    lines += ["", "Spearman correlation between targets:", "", corr.round(2).to_markdown(), ""]

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for i, t in enumerate(config.TARGETS):
        axes[0, i].hist(avg[t], bins=8, color="#457b9d", edgecolor="white")
        axes[0, i].set(title=f"{t} (average file)", ylabel="points")
        ax = axes[1, i]
        ax.errorbar(lab["point_id"], lab[f"{t}_mean"],
                    yerr=lab[f"{t}_absdiff"] / 2, fmt="o", color="#1d3557", capsize=3)
        ax.scatter(lab["point_id"], lab[f"{t}_rep1"], marker="x", color="#e63946", s=18, label="rep 1")
        ax.scatter(lab["point_id"], lab[f"{t}_rep2"], marker="+", color="#f4a261", s=30, label="rep 2")
        ax.set(title=f"{t}: replicates per point", xlabel="point")
    axes[1, 0].legend()
    savefig(fig, out, "labels_distribution.png")

    # handheld 18-band spectra, coloured by turbidity
    sp = spectra.groupby("point_id")[SPEC_COLS].median().join(avg.set_index("point_id"))
    wl = [int(c[:-2]) for c in SPEC_COLS]
    fig, ax = plt.subplots(figsize=(8, 4))
    norm = plt.Normalize(sp["turbidity"].min(), sp["turbidity"].max())
    for pid, r in sp.iterrows():
        ax.plot(wl, r[SPEC_COLS].values, color=plt.cm.viridis(norm(r["turbidity"])), lw=1)
        ax.annotate(str(pid), (wl[-1], r[SPEC_COLS].values[-1]), fontsize=6)
    ax.set(xlabel="wavelength (nm)", ylabel="sensor counts", yscale="log",
           title="Handheld 18-band spectrum per point (median of readings), colour = turbidity")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax, label="NTU")
    savefig(fig, out, "handheld_spectra.png")
    lines += [f"- Handheld spectral readings: {len(spectra)} rows, "
              f"{spectra.groupby('point_id').size().to_dict()} per point; zero values: "
              f"{int((spectra[SPEC_COLS] == 0).sum().sum())}", ""]

    # ------------------------------------------------ 4. pixel distributions
    rng = np.random.default_rng(0)
    samples = {b: {"dn": [], "refl": []} for b in config.MS_BANDS}
    sat_rows = []
    for pid, d in cap[cap["complete"]].groupby("point_id"):
        for _, c in d.head(args.pixel_captures).iterrows():
            for b in config.MS_BANDS:
                meta = inv[(inv["path"] == c[b])].iloc[0].to_dict()
                dn, refl, sat = load_band(c[b], meta)
                idx = rng.integers(0, dn.size, 20_000)
                samples[b]["dn"].append(dn.ravel()[idx])
                samples[b]["refl"].append(refl.ravel()[idx])
                sat_rows.append({"point_id": pid, "capture_idx": c["capture_idx"], "band": b,
                                 "saturated_frac": float(sat.mean())})
    sat_df = pd.DataFrame(sat_rows)
    sat_df.to_csv(out / "saturation_by_capture.csv", index=False)
    fig, axes = plt.subplots(2, 4, figsize=(15, 6))
    for i, b in enumerate(config.MS_BANDS):
        dn = np.concatenate(samples[b]["dn"]); rf = np.concatenate(samples[b]["refl"])
        axes[0, i].hist(dn, bins=100, color=BAND_COLORS[b]); axes[0, i].set_yscale("log")
        axes[0, i].axvline(3200, color="k", ls=":", lw=0.8)
        axes[0, i].set_title(f"{b}: raw DN (black level 3200 dotted)")
        rf = rf[np.isfinite(rf)]
        axes[1, i].hist(rf, bins=100, range=(0, np.percentile(rf, 99.5)), color=BAND_COLORS[b])
        axes[1, i].set_title(f"{b}: reflectance estimate")
    savefig(fig, out, "pixel_distributions.png")
    lines += ["## 4. Pixel values",
              f"- Sampled {args.pixel_captures} captures per point, 20k pixels per band image.",
              "- Saturated pixel fraction (DN = 65520) by band:", "",
              sat_df.groupby("band")["saturated_frac"].describe().round(4).to_markdown(), ""]

    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {out.resolve()}")


if __name__ == "__main__":
    main()
