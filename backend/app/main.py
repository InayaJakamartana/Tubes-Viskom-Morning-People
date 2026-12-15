"""FastAPI app: POST /api/analyze, GET /api/health.

Run (from the repo root):
  uvicorn app.main:app --reload --app-dir backend
If frontend/dist exists, the built website is served at / as well.
"""

from __future__ import annotations

import io
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import Settings, get_settings
from .inference import build_response, load_detector
from .schemas import AnalyzeResponse, Health, ViewCheck
from .viewcheck import check_view, exif_maker

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("parking")

ALLOWED_FORMATS = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
ALLOWED_CONTENT_TYPES = set(ALLOWED_FORMATS.values()) | {"image/jpg", "image/pjpeg", "application/octet-stream", ""}
Image.MAX_IMAGE_PIXELS = 60_000_000  # reject decompression bombs


class ApiError(HTTPException):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(status_code=status, detail={"code": code, "message": message})


def create_app(settings: Settings | None = None, detector=None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if detector is not None:
            app.state.detector, app.state.model_error = detector, None
        else:
            app.state.detector, app.state.model_error = load_detector(settings)
        if app.state.detector is None:
            log.error("No model loaded: %s", app.state.model_error)
        else:
            log.info("Model ready: %s (demo=%s, nms_free=%s, conf=%.2f)", app.state.detector.name,
                     app.state.detector.demo, app.state.detector.nms_free, settings.conf_threshold)
        yield

    app = FastAPI(title="Parking Space Availability API", version="1.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.frontend_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException):
        detail = exc.detail if isinstance(exc.detail, dict) else {"code": "error", "message": str(exc.detail)}
        return JSONResponse(status_code=exc.status_code, content={"detail": detail})

    @app.get("/api/health", response_model=Health)
    def health(request: Request) -> Health:
        det = request.app.state.detector
        return Health(
            status="ok" if det else "no_model",
            model_loaded=det is not None,
            model=det.name if det else None,
            demo=bool(det and det.demo),
            conf_threshold=settings.conf_threshold,
            nms_free=det.nms_free if det else settings.use_nms_free,
        )

    @app.post("/api/analyze", response_model=AnalyzeResponse, responses={400: {}, 413: {}, 415: {}, 503: {}})
    def analyze(request: Request, file: UploadFile = File(...)) -> AnalyzeResponse:
        det = request.app.state.detector
        if det is None:
            raise ApiError(503, "model_unavailable", request.app.state.model_error or "Model is not loaded.")

        if (file.content_type or "").lower() not in ALLOWED_CONTENT_TYPES:
            raise ApiError(415, "unsupported_type", "Unsupported file type. Use a JPG, PNG or WEBP image.")

        max_bytes = int(settings.max_upload_mb * 1024 * 1024)
        data = file.file.read(max_bytes + 1)  # in memory only, never written to disk
        if len(data) > max_bytes:
            raise ApiError(413, "file_too_large", f"File is too large. The limit is {settings.max_upload_mb:g} MB.")
        if not data:
            raise ApiError(400, "empty_file", "The uploaded file is empty.")

        try:
            img = Image.open(io.BytesIO(data))
            fmt = img.format
            if fmt not in ALLOWED_FORMATS:
                raise ApiError(415, "unsupported_type", "Unsupported file type. Use a JPG, PNG or WEBP image.")
            maker = exif_maker(img)  # camera maker only, for the CCTV-view hint; not logged
            img = ImageOps.exif_transpose(img)  # fix phone-camera rotation
            img = img.convert("RGB")
        except ApiError:
            raise
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError):
            raise ApiError(400, "invalid_image", "The file could not be read as an image.")
        finally:
            del data

        detections = det.predict(img)
        resp = build_response(detections, img.size, det, settings)
        reasons = check_view(maker, img.size, [s.confidence for s in resp.spots], [s.low_confidence for s in resp.spots])
        resp.view_check = ViewCheck(likely_cctv=not reasons, reasons=reasons)
        return resp

    if settings.frontend_dist.is_dir() and (settings.frontend_dist / "index.html").exists():
        app.mount("/", StaticFiles(directory=settings.frontend_dist, html=True), name="frontend")

    return app


app = create_app()
