"""Settings from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BACKEND_DIR.parent


def _bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def _path(name: str, default: Path) -> Path:
    v = os.getenv(name)
    if not v:
        return default
    p = Path(v)
    if p.is_absolute() or p.exists():
        return p
    # relative paths are tried against the repo root, then the backend folder
    for base in (REPO_DIR, BACKEND_DIR):
        if (base / p).exists():
            return base / p
    return p


@dataclass(frozen=True)
class Settings:
    model_path: Path = field(default_factory=lambda: _path("MODEL_PATH", BACKEND_DIR / "models" / "best.pt"))
    conf_threshold: float = field(default_factory=lambda: float(os.getenv("CONF_THRESHOLD", "0.25")))
    low_conf_threshold: float = field(default_factory=lambda: float(os.getenv("LOW_CONF_THRESHOLD", "0.5")))
    # YOLO26 one-to-one head (NMS-free) or one-to-many head + NMS. E5 evaluation (2026-12-13): NMS scored at
    # least as well on every test set, so NMS is the default.
    use_nms_free: bool = field(default_factory=lambda: _bool("USE_NMS_FREE", False))
    # NMS settings (used only when use_nms_free is False). Class-agnostic NMS stops an "empty" and an
    # "occupied" box surviving on the same stall; 0.5 IoU removes stacked duplicates.
    nms_iou: float = field(default_factory=lambda: float(os.getenv("NMS_IOU", "0.5")))
    agnostic_nms: bool = field(default_factory=lambda: _bool("AGNOSTIC_NMS", True))
    imgsz: int | None = field(default_factory=lambda: int(os.environ["IMGSZ"]) if os.getenv("IMGSZ") else None)
    device: str | None = field(default_factory=lambda: os.getenv("DEVICE") or None)
    max_upload_mb: float = field(default_factory=lambda: float(os.getenv("MAX_UPLOAD_MB", "10")))
    frontend_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            o.strip() for o in os.getenv("FRONTEND_ORIGIN", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()
        )
    )
    frontend_dist: Path = field(default_factory=lambda: _path("FRONTEND_DIST", REPO_DIR / "frontend" / "dist"))
    # Synthetic detections for UI development when no trained weights exist yet. Never real results.
    demo_mode: bool = field(default_factory=lambda: _bool("DEMO_MODE", False))


def get_settings() -> Settings:
    return Settings()
