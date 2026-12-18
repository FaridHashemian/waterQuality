"""Find where a sample point (lat, lon) falls inside a nadir drone image.

Simple flat-ground pinhole model: good to a few metres for a nadir shot at
120 m, which is enough to centre a feature window on the sampling spot.
Check it with the quick-look images that 02_build_features.py --quicklook writes.
"""
from __future__ import annotations

import math

EARTH_M_PER_DEG = 111_320.0


def camera_heading(meta: dict) -> float:
    """Direction (deg from north, clockwise) that the top of the image faces.

    The MS cameras report gimbal roll 180 with yaw rotated by 180, which is the
    same physical pose as the RGB camera, so fold that back.
    """
    yaw = float(meta.get("gimbal_yaw", meta.get("flight_yaw", 0.0)))
    if abs(abs(float(meta.get("gimbal_roll", 0.0))) - 180) < 5:
        yaw += 180
    return (yaw + 180) % 360 - 180


def gsd_m(meta: dict) -> float:
    """Ground sampling distance (m/pixel) = height above take-off / focal length in px."""
    return float(meta["alt_rel_m"]) / float(meta["focal_px"])


def latlon_to_pixel(lat: float, lon: float, meta: dict) -> tuple[float, float]:
    """Pixel (col, row) of a ground point in the image described by meta."""
    d_north = (lat - meta["lat"]) * EARTH_M_PER_DEG
    d_east = (lon - meta["lon"]) * EARTH_M_PER_DEG * math.cos(math.radians(meta["lat"]))
    h = math.radians(camera_heading(meta))
    forward = d_north * math.cos(h) + d_east * math.sin(h)    # towards image top
    right = d_east * math.cos(h) - d_north * math.sin(h)      # towards image right
    g = gsd_m(meta)
    return meta["cx"] + right / g, meta["cy"] - forward / g


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    dn = (lat2 - lat1) * EARTH_M_PER_DEG
    de = (lon2 - lon1) * EARTH_M_PER_DEG * math.cos(math.radians(lat1))
    return math.hypot(dn, de)
