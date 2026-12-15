"""Heuristic check: does the photo look like the fixed, elevated CCTV view the model was trained on?

There is no viewpoint classifier. These are cheap signals, each with a reason code the website explains:
  aerial_camera   EXIF camera maker is a drone maker (top-down views are not in the training data)
  phone_camera    EXIF camera maker is a phone maker (handheld, usually ground level)
  portrait        taller than wide (CCTV frames are landscape)
  weak_detection  very few stalls, or nearly all of them low confidence (what E5 does on drone and deck photos)

Thresholds were set on our own checks (2026-12-14): the 12 CCTV test-split samples have median confidence
0.88-0.96 and at most 6% low-confidence stalls; the drone photo gives 3 stalls, all low confidence (median 0.27);
a real low-mounted CCTV photo had about 59% low-confidence stalls and must NOT be flagged, hence the 75% rule.
EXIF is read in memory only and never logged or stored.
"""

from __future__ import annotations

import statistics

from PIL import Image

DRONE_MAKERS = ("dji", "parrot", "autel", "skydio", "yuneec", "hubsan", "fimi")
PHONE_MAKERS = ("apple", "samsung", "google", "xiaomi", "redmi", "huawei", "honor", "oppo", "vivo", "oneplus",
                "realme", "motorola", "nokia", "hmd", "lg", "sony", "asus", "infinix", "tecno", "poco", "nothing")

MIN_STALLS = 5
LOW_SHARE = 0.75
LOW_MEDIAN = 0.40


def exif_maker(img: Image.Image) -> str:
    try:
        make = img.getexif().get(271)  # 271 = Make
    except Exception:
        return ""
    return str(make or "").strip().lower()


def check_view(maker: str, size: tuple[int, int], confidences: list[float], low_flags: list[bool]) -> list[str]:
    reasons: list[str] = []
    first = maker.split()[0] if maker else ""
    if any(maker.startswith(m) for m in DRONE_MAKERS):
        reasons.append("aerial_camera")
    elif first in PHONE_MAKERS:
        reasons.append("phone_camera")
    w, h = size
    if h > w * 1.05:
        reasons.append("portrait")
    n = len(confidences)
    if n < MIN_STALLS or (sum(low_flags) / n >= LOW_SHARE and statistics.median(confidences) < LOW_MEDIAN):
        reasons.append("weak_detection")
    return reasons
