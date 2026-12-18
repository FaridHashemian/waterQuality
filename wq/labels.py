"""Load the lab labels and the handheld 18-band spectral readings.

The complete workbook has two lab replicates per point. Some replicates are
censored ("<1" below detection, ">12" above range). We keep the raw text, a
numeric value, and a flag, so later models can decide how to treat them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SPEC_COLS = ["410nm", "435nm", "460nm", "485nm", "510nm", "535nm", "560nm", "585nm", "610nm",
             "645nm", "680nm", "705nm", "730nm", "760nm", "810nm", "860nm", "900nm", "940nm"]

# Column positions of the replicate pairs in sheet "Combined Data" (header row 2)
REP_COLS = {"nitrate": (24, 25), "nitrite": (26, 27), "potassium": (28, 29), "turbidity": (30, 31)}


def parse_censored(x) -> tuple[float, str]:
    """'<1' -> (0.5, 'below'); '>12' -> (12.0, 'above'); 3.1 -> (3.1, '').

    Below-detection values are set to half the limit (a common, simple choice).
    Above-range values are set to the limit, so they are a lower bound.
    """
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan, ""
    s = str(x).strip()
    if s.startswith("<"):
        return float(s[1:]) / 2, "below"
    if s.startswith(">"):
        return float(s[1:]), "above"
    return float(s), ""


def load_average_labels(path: Path) -> pd.DataFrame:
    """WaterQulaityParameters.xlsx: one row per point with the averaged lab values."""
    df = pd.read_excel(path)
    df.columns = ["point_id", "nitrate", "potassium", "turbidity"]
    return df.astype({"point_id": int})


def load_full_labels(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (lab, spectra).

    lab: one row per point with both replicates (value + censor flag), their mean,
         the replicate difference, and the point's GPS position.
    spectra: one row per handheld sensor reading (several per point), 18 bands.
    """
    raw = pd.read_excel(path, sheet_name="Combined Data", header=None)
    body = raw.iloc[2:].reset_index(drop=True)
    header = list(raw.iloc[1])
    spectra = body.iloc[:, :24].copy()
    spectra.columns = header[:24]
    spectra["Point"] = pd.to_numeric(spectra["Point"]).ffill()
    spectra = spectra.dropna(subset=["Count"]).rename(columns={"Point": "point_id"})
    spectra["point_id"] = spectra["point_id"].astype(int)
    spectra[SPEC_COLS] = spectra[SPEC_COLS].apply(pd.to_numeric, errors="coerce")

    # lab values are on the first row of each point block
    first = body[pd.to_numeric(body[0], errors="coerce").notna()]
    rows = []
    for _, r in first.iterrows():
        pid = int(r[0])
        rec = {"point_id": pid, "lat": float(r[2]), "lon": float(r[3])}
        for name, (c1, c2) in REP_COLS.items():
            v1, f1 = parse_censored(r[c1])
            v2, f2 = parse_censored(r[c2])
            rec.update({f"{name}_rep1": v1, f"{name}_rep2": v2,
                        f"{name}_censored": ",".join(x for x in (f1, f2) if x),
                        f"{name}_mean": np.nanmean([v1, v2]),
                        f"{name}_absdiff": abs(v1 - v2)})
        rows.append(rec)
    lab = pd.DataFrame(rows)

    # point position = median of all handheld GPS fixes (point 6 and 10 have several)
    pos = spectra.groupby("point_id")[["Latitude", "Longitude"]].median()
    lab = lab.drop(columns=["lat", "lon"]).merge(
        pos.rename(columns={"Latitude": "lat", "Longitude": "lon"}).reset_index(), on="point_id")
    return lab, spectra
