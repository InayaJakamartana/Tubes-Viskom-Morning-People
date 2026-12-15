"""Shared helpers for the PKLot scripts (parsing the original UFPR XML release).

Verified against real PKLot XML files (2026-12-09):

    <parking id="pucpr">
      <space id="1" occupied="0">
        <rotatedRect><center x y/><size w h/><angle d/></rotatedRect>
        <contour><point x y/> x4</contour>
      </space>

Observed quirks:
- some <space> elements have no `occupied` attribute ("unknown"): dropped.
- some <contour> elements are empty: fall back to <rotatedRect>.
- folder date can differ from the file's own timestamp
  (e.g. PUCPR/Cloudy/2012-09-16/2012-10-16_14_03_43.xml): the day key is
  taken from the file name, which is the capture time.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CAMERAS = ("PUCPR", "UFPR04", "UFPR05")
WEATHERS = ("Sunny", "Cloudy", "Rainy")
CLASS_NAMES = {0: "empty_spot", 1: "occupied_spot"}


@dataclass(frozen=True)
class Frame:
    """One PKLot image with its annotation file."""

    rel_jpg: str  # posix path relative to the PKLot root, e.g. UFPR04/Sunny/2012-12-07/2012-12-07_10_00_00.jpg
    camera: str
    weather: str
    day: str  # YYYY-MM-DD, from the file name
    stem: str  # file name without extension (timestamp)

    @property
    def rel_xml(self) -> str:
        return self.rel_jpg[:-4] + ".xml"

    @property
    def out_name(self) -> str:
        """Flat, unique file name used inside the converted datasets."""
        return f"{self.camera}_{self.stem}"


@dataclass
class Space:
    occupied: int  # 0 = empty, 1 = occupied
    corners: np.ndarray  # (4, 2) float pixel coordinates
    from_contour: bool


def scan_frames(root: Path) -> list[Frame]:
    """Find every jpg that has a matching xml under <root>/<camera>/<weather>/<day>/."""
    frames: list[Frame] = []
    for jpg in sorted(root.rglob("*.jpg")):
        if not jpg.with_suffix(".xml").exists():
            continue
        rel = jpg.relative_to(root).as_posix()
        parts = rel.split("/")
        if len(parts) != 4 or parts[0] not in CAMERAS or parts[1] not in WEATHERS:
            continue
        stem = jpg.stem
        frames.append(Frame(rel_jpg=rel, camera=parts[0], weather=parts[1], day=stem[:10], stem=stem))
    return frames


def label_coverage(xml_path: Path) -> tuple[int, int]:
    """(number of <space> elements, number with a known occupied flag).

    Some frames have almost every space "unknown" (seen: 1 of 100 in a PUCPR frame). Visible but
    unlabeled stalls look like background to the detector, so such frames are filtered out.
    """
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return 0, 0
    spaces = list(root.iter("space"))
    return len(spaces), sum(1 for s in spaces if s.get("occupied") in ("0", "1"))


def parse_spaces(xml_path: Path) -> tuple[list[Space], dict]:
    """Parse one PKLot XML. Returns usable spaces and counters for skipped ones."""
    import cv2  # local import so make_splits.py does not need OpenCV

    stats = {"unknown": 0, "contour_fallback": 0, "degenerate": 0}
    root = ET.parse(xml_path).getroot()
    spaces: list[Space] = []
    for sp in root.iter("space"):
        occ = sp.get("occupied")
        if occ not in ("0", "1"):
            stats["unknown"] += 1
            continue

        pts = []
        contour = sp.find("contour")
        if contour is not None:
            pts = [(float(p.get("x")), float(p.get("y"))) for p in contour.findall("point")]

        if len(pts) >= 3:
            rect = cv2.minAreaRect(np.asarray(pts, dtype=np.float32))
            from_contour = True
        else:
            rr = sp.find("rotatedRect")
            if rr is None:
                stats["degenerate"] += 1
                continue
            c, s, a = rr.find("center"), rr.find("size"), rr.find("angle")
            rect = (
                (float(c.get("x")), float(c.get("y"))),
                (float(s.get("w")), float(s.get("h"))),
                float(a.get("d")),
            )
            from_contour = False
            stats["contour_fallback"] += 1

        (w, h) = rect[1]
        if w < 2 or h < 2:
            stats["degenerate"] += 1
            continue
        corners = cv2.boxPoints(rect).astype(np.float64)
        spaces.append(Space(occupied=int(occ), corners=corners, from_contour=from_contour))
    return spaces, stats
