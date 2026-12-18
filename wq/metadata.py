"""Read DJI XMP metadata and build an inventory of every image file.

A DJI M3M "capture" is one trigger of the camera: one RGB JPG (_D.JPG) plus four
multispectral TIFs (_MS_G/_MS_R/_MS_RE/_MS_NIR). All five share the 4-digit
capture index in the file name and the XMP CaptureUUID. The timestamp in the
file name can differ by a second between the JPG and the TIFs, and it is local
time UTC+8, so we group on the index and use XMP UTCAtExposure for time.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

FNAME_RE = re.compile(
    r"DJI_(?P<stamp>\d{14})_(?P<idx>\d{4})_(?P<kind>D|MS_G|MS_R|MS_RE|MS_NIR)\.(?:JPG|TIF)$",
    re.IGNORECASE,
)

# XMP fields we keep (name in file -> column name)
XMP_FIELDS = {
    "drone-dji:UTCAtExposure": "utc",
    "drone-dji:CaptureUUID": "capture_uuid",
    "drone-dji:GpsLatitude": "lat",
    "drone-dji:GpsLongitude": "lon",
    "drone-dji:AbsoluteAltitude": "alt_abs_m",
    "drone-dji:RelativeAltitude": "alt_rel_m",
    "drone-dji:GimbalYawDegree": "gimbal_yaw",
    "drone-dji:GimbalPitchDegree": "gimbal_pitch",
    "drone-dji:GimbalRollDegree": "gimbal_roll",
    "drone-dji:FlightYawDegree": "flight_yaw",
    "drone-dji:FlightPitchDegree": "flight_pitch",
    "drone-dji:FlightRollDegree": "flight_roll",
    "drone-dji:RtkFlag": "rtk_flag",
    "drone-dji:CalibratedFocalLength": "focal_px",
    "drone-dji:CalibratedOpticalCenterX": "cx",
    "drone-dji:CalibratedOpticalCenterY": "cy",
    "drone-dji:BandName": "band",
    "drone-dji:BlackLevel": "black_level",
    "drone-dji:SensorGain": "gain",
    "drone-dji:ExposureTime": "exposure_us",
    "drone-dji:SensorGainAdjustment": "gain_adjust",
    "drone-dji:Irradiance": "irradiance",
    "drone-dji:VignettingData": "vignetting",
    "Camera:VignettingCenter": "vignetting_center",
    "drone-dji:CalibratedHMatrix": "h_matrix",
}
NUMERIC = {
    "lat", "lon", "alt_abs_m", "alt_rel_m", "gimbal_yaw", "gimbal_pitch", "gimbal_roll",
    "flight_yaw", "flight_pitch", "flight_roll", "rtk_flag", "focal_px", "cx", "cy",
    "black_level", "gain", "exposure_us", "gain_adjust", "irradiance",
}


def _xmp_packet(path: Path, max_bytes: int = 256_000) -> str:
    """The XMP packet sits near the start of DJI files; read only the head."""
    with open(path, "rb") as f:
        head = f.read(max_bytes)
    i, j = head.find(b"<x:xmpmeta"), head.find(b"</x:xmpmeta>")
    if i < 0 or j < 0:
        return ""
    return head[i:j].decode("utf-8", errors="ignore")


def read_xmp(path: str | Path) -> dict:
    """Return the XMP_FIELDS of one image as a flat dict (missing fields are absent)."""
    xmp = _xmp_packet(Path(path))
    out: dict = {}
    for key, col in XMP_FIELDS.items():
        m = re.search(rf'{re.escape(key)}="([^"]*)"', xmp)          # attribute form
        if m:
            val = m.group(1)
        else:                                                       # element form (rdf:Seq)
            m = re.search(rf"<{re.escape(key)}>(.*?)</{re.escape(key)}>", xmp, re.S)
            if not m:
                continue
            items = re.findall(r"<rdf:li>([^<]*)</rdf:li>", m.group(1))
            val = ",".join(items) if items else m.group(1).strip()
        if col in NUMERIC:
            try:
                val = float(val)
            except ValueError:
                pass
        out[col] = val
    return out


def list_images(july_dir: Path) -> pd.DataFrame:
    """One row per image file found in W1..W15 (file names only, no pixels read)."""
    rows = []
    for point_dir in sorted(july_dir.glob("W*"), key=lambda p: int(p.name[1:]) if p.name[1:].isdigit() else 999):
        if not point_dir.is_dir() or not point_dir.name[1:].isdigit():
            continue
        for f in sorted(point_dir.iterdir()):
            m = FNAME_RE.match(f.name)
            if not m:
                continue
            kind = m.group("kind").upper()
            rows.append({
                "point_id": int(point_dir.name[1:]),
                "capture_idx": int(m.group("idx")),
                "kind": "RGB" if kind == "D" else kind.replace("MS_", ""),
                "fname_stamp_utc8": m.group("stamp"),
                "path": str(f),
                "size_mb": f.stat().st_size / 1e6,
            })
    return pd.DataFrame(rows)


def build_inventory(july_dir: Path, read_metadata: bool = True) -> pd.DataFrame:
    """Images table plus XMP metadata (one row per file)."""
    df = list_images(july_dir)
    if read_metadata and len(df):
        meta = pd.DataFrame([read_xmp(p) for p in df["path"]])
        df = pd.concat([df.reset_index(drop=True), meta], axis=1)
        df["utc"] = pd.to_datetime(df["utc"], errors="coerce")
    return df


def captures_table(inv: pd.DataFrame) -> pd.DataFrame:
    """One row per (point, capture): which of the 5 files exist and capture-level metadata."""
    have = inv.pivot_table(index=["point_id", "capture_idx"], columns="kind",
                           values="path", aggfunc="first")
    for k in ["RGB", "G", "R", "RE", "NIR"]:
        if k not in have:
            have[k] = None
    cap = have[["RGB", "G", "R", "RE", "NIR"]].copy()
    cap["n_files"] = cap.notna().sum(axis=1)
    cap["complete"] = cap["n_files"] == 5
    cap = cap.reset_index()
    if "utc" in inv:
        first = (inv.sort_values("kind").groupby(["point_id", "capture_idx"])
                 [["utc", "lat", "lon", "alt_rel_m", "flight_yaw", "rtk_flag"]].first().reset_index())
        cap = cap.merge(first, on=["point_id", "capture_idx"], how="left")
        nuuid = inv.groupby(["point_id", "capture_idx"])["capture_uuid"].nunique().rename("n_uuid")
        cap = cap.merge(nuuid.reset_index(), on=["point_id", "capture_idx"], how="left")
    return cap
