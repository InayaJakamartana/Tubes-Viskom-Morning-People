"""Response models for the API (schema from project.md, plus a few fields the dashboard needs)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ImageSize(BaseModel):
    width: int
    height: int


class Spot(BaseModel):
    id: int
    status: Literal["available", "occupied"]
    confidence: float
    low_confidence: bool
    polygon: list[list[float]] = Field(description="4 corners [[x, y], ...] in original image pixels")


class Summary(BaseModel):
    total: int
    available: int
    occupied: int
    occupancy_pct: float


class ViewCheck(BaseModel):
    likely_cctv: bool = Field(description="false when the photo does not look like an elevated CCTV view")
    reasons: list[Literal["aerial_camera", "phone_camera", "portrait", "weak_detection"]] = []


class AnalyzeResponse(BaseModel):
    image: ImageSize
    spots: list[Spot]
    summary: Summary
    available_ids: list[int]
    occupied_ids: list[int]
    inference_ms: int
    conf_threshold: float
    low_conf_threshold: float
    nms_free: bool
    model: str
    demo: bool = Field(False, description="true only in DEMO_MODE: synthetic boxes, not model output")
    view_check: ViewCheck = Field(default_factory=lambda: ViewCheck(likely_cctv=True))


class Health(BaseModel):
    status: Literal["ok", "no_model"]
    model_loaded: bool
    model: str | None
    demo: bool
    conf_threshold: float
    nms_free: bool


class ErrorBody(BaseModel):
    code: str
    message: str
