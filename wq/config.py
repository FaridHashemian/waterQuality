"""Paths and fixed facts about the data.

Expected layout (Windows GPU machine, same idea on any OS):

    <parent>/
        WaterQuality/        data: vedmani/WaterQ_July1/W1..W15, label workbooks, ...
        waterQuality/        this repo (git clone), any folder name works

The data folder is found in this order:
  1. --data-root on the command line
  2. the WQ_DATA_ROOT environment variable
  3. a folder named WaterQuality next to the repo
  4. the repo folder itself, if the data was copied into it (Windows folder names are
     case-insensitive, so "WaterQuality" and "waterQuality" cannot both exist side by side)
A folder counts as the data root if it contains vedmani/WaterQ_July1.

All outputs go to <repo>/outputs, whatever the current working directory is.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = REPO_ROOT / "outputs"

JULY_DIR = Path("vedmani") / "WaterQ_July1"          # relative to the data root
LABELS_AVG = JULY_DIR / "WaterQulaityParameters.xlsx"
LABELS_FULL = JULY_DIR / "7-22-2025 Complete Water Data.xlsx"
DATA_FOLDER_NAME = "WaterQuality"

# DJI Mavic 3 Multispectral (M3M)
MS_BANDS = ["G", "R", "RE", "NIR"]                       # file suffix _MS_<band>.TIF
BAND_NM = {"G": 560, "R": 650, "RE": 730, "NIR": 860}
SATURATED_DN = 65520                                     # 12-bit data stored x16 in uint16
TARGETS = ["nitrate", "potassium", "turbidity"]


def _is_data_root(p: Path) -> bool:
    return (p / JULY_DIR).is_dir()


def find_data_root(cli_value: str | Path | None = None) -> Path:
    """Resolve the data folder (see the module docstring for the search order)."""
    candidates: list[tuple[str, Path]] = []
    if cli_value:
        candidates.append(("--data-root", Path(cli_value)))
    if os.environ.get("WQ_DATA_ROOT"):
        candidates.append(("WQ_DATA_ROOT", Path(os.environ["WQ_DATA_ROOT"])))
    candidates += [("next to the repo", REPO_ROOT.parent / DATA_FOLDER_NAME),
                   ("repo folder", REPO_ROOT)]
    for source, p in candidates:
        p = p.expanduser().resolve()
        if _is_data_root(p):
            return p
        if source in ("--data-root", "WQ_DATA_ROOT"):
            raise FileNotFoundError(
                f"{source} = {p} does not contain {JULY_DIR}. Point it at the folder that holds 'vedmani'.")
    tried = "\n  ".join(str(p) for _, p in candidates)
    raise FileNotFoundError(
        f"Could not find the data folder (one that contains {JULY_DIR}). Tried:\n  {tried}\n"
        "Pass --data-root <path> or set the WQ_DATA_ROOT environment variable.")
