"""Paths and fixed facts about the data. Change DATA_ROOT or pass --data-root."""
from pathlib import Path

# Default location on Farid's Mac. Every script also accepts --data-root.
DATA_ROOT = Path("/Users/farid/Downloads/WaterQuality")
JULY_DIR = Path("vedmani/WaterQ_July1")          # relative to DATA_ROOT
LABELS_AVG = JULY_DIR / "WaterQulaityParameters.xlsx"
LABELS_FULL = JULY_DIR / "7-22-2025 Complete Water Data.xlsx"

# DJI Mavic 3 Multispectral (M3M)
MS_BANDS = ["G", "R", "RE", "NIR"]                       # file suffix _MS_<band>.TIF
BAND_NM = {"G": 560, "R": 650, "RE": 730, "NIR": 860}
SATURATED_DN = 65520                                     # 12-bit data stored x16 in uint16
TARGETS = ["nitrate", "potassium", "turbidity"]
