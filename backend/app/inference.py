"""Model loading, prediction and post-processing.

Uploaded images are only ever held in memory here; nothing is written to disk or logged.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from PIL import Image

from .config import Settings
from .numbering import assign_spot_order
from .schemas import AnalyzeResponse, ImageSize, Spot, Summary

log = logging.getLogger(__name__)


@dataclass
class Detections:
    polygons: np.ndarray  # (N, 4, 2) float, original image pixels
    status: list[str]  # "available" | "occupied"
    confidence: np.ndarray  # (N,)
    inference_ms: int


class Detector(Protocol):
    name: str
    demo: bool
    nms_free: bool

    def predict(self, image: Image.Image) -> Detections: ...


def _status_map(names: dict[int, str]) -> dict[int, str]:
    """Map model class ids to statuses, by name when possible (0 = empty_spot, 1 = occupied_spot)."""
    if len(names) != 2:
        raise ValueError(
            f"Expected a 2-class parking model (empty_spot, occupied_spot), got {len(names)} classes: "
            f"{list(names.values())[:6]}... Did you load a pretrained COCO/DOTA checkpoint instead of best.pt?"
        )
    out = {}
    for k, v in names.items():
        low = v.lower()
        if "occup" in low:
            out[int(k)] = "occupied"
        elif "empty" in low or "avail" in low or "free" in low:
            out[int(k)] = "available"
    if sorted(out.values()) != ["available", "occupied"]:
        log.warning("Class names %s not recognized, falling back to 0=available, 1=occupied", names)
        out = {0: "available", 1: "occupied"}
    return out


class YoloDetector:
    """YOLO26-OBB (or a YOLO26 HBB control model, whose boxes are returned as 4-corner polygons)."""

    demo = False

    def __init__(self, settings: Settings):
        from ultralytics import YOLO  # heavy import, only when a real model is used

        self.settings = settings
        self.model = YOLO(str(settings.model_path))
        self.task = self.model.task
        if self.task not in ("obb", "detect"):
            raise ValueError(f"Unsupported model task '{self.task}' (need obb or detect)")
        self.status_of = _status_map(self.model.names)
        self.name = settings.model_path.name
        self.nms_free = settings.use_nms_free
        self._lock = threading.Lock()  # one prediction at a time on a shared model
        # warm-up so the first request is not slow
        self.predict(Image.new("RGB", (640, 384)))

    def predict(self, image: Image.Image) -> Detections:
        # Ultralytics 8.4: nms=False -> YOLO26 one-to-one head (NMS-free); nms=None -> one-to-many head + NMS
        kwargs = dict(conf=self.settings.conf_threshold, verbose=False, nms=False if self.nms_free else None)
        if not self.nms_free:
            kwargs.update(iou=self.settings.nms_iou, agnostic_nms=self.settings.agnostic_nms)
        if self.settings.imgsz:
            kwargs["imgsz"] = self.settings.imgsz
        if self.settings.device:
            kwargs["device"] = self.settings.device
        with self._lock:
            t0 = time.perf_counter()
            result = self.model.predict(image, **kwargs)[0]
            ms = int(round((time.perf_counter() - t0) * 1000))

        if self.task == "obb" and result.obb is not None:
            polys = result.obb.xyxyxyxy.cpu().numpy().astype(np.float64)
            cls = result.obb.cls.cpu().numpy().astype(int)
            conf = result.obb.conf.cpu().numpy().astype(np.float64)
        else:
            xyxy = result.boxes.xyxy.cpu().numpy().astype(np.float64)
            polys = np.stack(
                [xyxy[:, [0, 1]], xyxy[:, [2, 1]], xyxy[:, [2, 3]], xyxy[:, [0, 3]]], axis=1
            ) if len(xyxy) else np.zeros((0, 4, 2))
            cls = result.boxes.cls.cpu().numpy().astype(int)
            conf = result.boxes.conf.cpu().numpy().astype(np.float64)
        return Detections(polys.reshape(-1, 4, 2), [self.status_of[int(c)] for c in cls], conf, ms)


class DemoDetector:
    """Synthetic rotated stalls for frontend development. Results are labelled demo=true in the API."""

    name = "demo"
    demo = True
    nms_free = True

    def predict(self, image: Image.Image) -> Detections:
        t0 = time.perf_counter()
        w, h = image.size
        seed = int(hashlib.sha1(image.resize((16, 16)).tobytes()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        polys, status, conf = [], [], []
        rows, cols = 3, 8
        sw, sh = w / (cols + 2), h / (rows * 2 + 1)
        angle = np.deg2rad(rng.uniform(-25, 25))
        rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        half = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [sw * 0.42, sh * 0.8]
        for r in range(rows):
            for c in range(cols):
                center = np.array([sw * (c + 1.5), sh * (2 * r + 1.5)])
                polys.append(center + (half @ rot.T) * [1, 0.6])
                status.append("occupied" if rng.random() < 0.55 else "available")
                conf.append(float(rng.uniform(0.3, 0.98)))
        ms = int(round((time.perf_counter() - t0) * 1000))
        return Detections(np.asarray(polys), status, np.asarray(conf), ms)


def load_detector(settings: Settings) -> tuple[Detector | None, str | None]:
    """Returns (detector, error message)."""
    if settings.demo_mode:
        log.warning("DEMO_MODE is on: the API returns synthetic stalls, not model output")
        return DemoDetector(), None
    if not settings.model_path.exists():
        return None, f"Model weights not found at {settings.model_path}. Set MODEL_PATH or copy best.pt there."
    try:
        return YoloDetector(settings), None
    except Exception as e:  # surfaced via /api/health and 503 on /api/analyze
        log.exception("Failed to load model")
        return None, str(e)


def build_response(det: Detections, image_size: tuple[int, int], detector: Detector, settings: Settings) -> AnalyzeResponse:
    w, h = image_size
    polys = det.polygons.copy()
    if len(polys):
        polys[:, :, 0] = polys[:, :, 0].clip(0, w)
        polys[:, :, 1] = polys[:, :, 1].clip(0, h)
    order = assign_spot_order(list(polys))

    spots: list[Spot] = []
    for new_id, i in enumerate(order, start=1):
        c = float(det.confidence[i])
        spots.append(
            Spot(
                id=new_id,
                status=det.status[i],
                confidence=round(c, 4),
                low_confidence=c < settings.low_conf_threshold,
                polygon=[[round(float(x), 1), round(float(y), 1)] for x, y in polys[i]],
            )
        )
    available = [s.id for s in spots if s.status == "available"]
    occupied = [s.id for s in spots if s.status == "occupied"]
    total = len(spots)
    return AnalyzeResponse(
        image=ImageSize(width=w, height=h),
        spots=spots,
        summary=Summary(
            total=total,
            available=len(available),
            occupied=len(occupied),
            occupancy_pct=round(100.0 * len(occupied) / total, 1) if total else 0.0,
        ),
        available_ids=available,
        occupied_ids=occupied,
        inference_ms=det.inference_ms,
        conf_threshold=settings.conf_threshold,
        low_conf_threshold=settings.low_conf_threshold,
        nms_free=detector.nms_free,
        model=detector.name,
        demo=detector.demo,
    )
