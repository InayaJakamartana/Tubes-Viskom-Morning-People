import io
from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.inference import Detections
from app.main import create_app


class FakeDetector:
    name = "fake.pt"
    demo = False
    nms_free = True

    def __init__(self, n=4):
        self.n = n
        self.seen_sizes = []

    def predict(self, image):
        self.seen_sizes.append(image.size)
        polys = [np.array([[x, 10], [x + 30, 10], [x + 30, 70], [x, 70]], float) for x in range(10, 10 + 40 * self.n, 40)][::-1]
        status = ["occupied" if i % 2 else "available" for i in range(self.n)]
        conf = np.linspace(0.3, 0.9, self.n)
        return Detections(np.asarray(polys).reshape(-1, 4, 2), status, conf, 12)


def make_client(detector=None, **overrides):
    s = replace(Settings(), frontend_dist=Settings().frontend_dist / "__none__", **overrides)
    app = create_app(s, detector=detector if detector is not None else FakeDetector())
    return TestClient(app)


def img_bytes(fmt="JPEG", size=(320, 180), exif_orientation=None):
    buf = io.BytesIO()
    im = Image.new("RGB", size, (90, 90, 90))
    kw = {}
    if exif_orientation:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation
        kw["exif"] = exif
    im.save(buf, fmt, **kw)
    return buf.getvalue()


def test_health():
    with make_client() as c:
        r = c.get("/api/health")
        assert r.status_code == 200
        assert r.json()["model_loaded"] is True


def test_analyze_schema_and_numbering():
    with make_client() as c:
        r = c.post("/api/analyze", files={"file": ("lot.jpg", img_bytes(), "image/jpeg")})
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["image"] == {"width": 320, "height": 180}
        assert [s["id"] for s in j["spots"]] == [1, 2, 3, 4]
        # numbered left to right in one row
        xs = [s["polygon"][0][0] for s in j["spots"]]
        assert xs == sorted(xs)
        assert j["summary"]["total"] == 4
        assert j["summary"]["available"] + j["summary"]["occupied"] == 4
        assert j["available_ids"] == [s["id"] for s in j["spots"] if s["status"] == "available"]
        assert j["summary"]["occupancy_pct"] == round(100 * j["summary"]["occupied"] / 4, 1)
        assert j["conf_threshold"] == 0.25
        assert any(s["low_confidence"] for s in j["spots"])
        assert j["demo"] is False


@pytest.mark.parametrize("fmt,ctype", [("PNG", "image/png"), ("WEBP", "image/webp")])
def test_png_webp_accepted(fmt, ctype):
    with make_client() as c:
        r = c.post("/api/analyze", files={"file": ("x", img_bytes(fmt), ctype)})
        assert r.status_code == 200


def test_exif_rotation_applied():
    det = FakeDetector()
    with make_client(det) as c:
        r = c.post("/api/analyze", files={"file": ("p.jpg", img_bytes(size=(320, 180), exif_orientation=6), "image/jpeg")})
        assert r.status_code == 200
        assert r.json()["image"] == {"width": 180, "height": 320}
        assert det.seen_sizes[-1] == (180, 320)


def test_rejects_wrong_type():
    with make_client() as c:
        r = c.post("/api/analyze", files={"file": ("x.gif", b"GIF89a....", "image/gif")})
        assert r.status_code == 415
        assert r.json()["detail"]["code"] == "unsupported_type"


def test_rejects_gif_disguised_as_jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (10, 10)).save(buf, "GIF")
    with make_client() as c:
        r = c.post("/api/analyze", files={"file": ("x.jpg", buf.getvalue(), "image/jpeg")})
        assert r.status_code == 415


def test_rejects_garbage():
    with make_client() as c:
        r = c.post("/api/analyze", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
        assert r.status_code == 400
        assert r.json()["detail"]["code"] == "invalid_image"


def test_rejects_too_large():
    with make_client(max_upload_mb=0.001) as c:
        r = c.post("/api/analyze", files={"file": ("x.jpg", img_bytes(size=(400, 400)) + b"0" * 2000, "image/jpeg")})
        assert r.status_code == 413
        assert r.json()["detail"]["code"] == "file_too_large"


def test_no_detections_returns_empty_list():
    with make_client(FakeDetector(n=0)) as c:
        r = c.post("/api/analyze", files={"file": ("x.jpg", img_bytes(), "image/jpeg")})
        assert r.status_code == 200
        j = r.json()
        assert j["spots"] == [] and j["summary"]["total"] == 0 and j["summary"]["occupancy_pct"] == 0


def test_model_missing_gives_503(tmp_path):
    s = replace(Settings(), model_path=tmp_path / "missing.pt", demo_mode=False, frontend_dist=tmp_path)
    with TestClient(create_app(s)) as c:
        assert c.get("/api/health").json()["model_loaded"] is False
        r = c.post("/api/analyze", files={"file": ("x.jpg", img_bytes(), "image/jpeg")})
        assert r.status_code == 503
        assert r.json()["detail"]["code"] == "model_unavailable"


def test_demo_mode(tmp_path):
    s = replace(Settings(), model_path=tmp_path / "missing.pt", demo_mode=True, frontend_dist=tmp_path)
    with TestClient(create_app(s)) as c:
        j = c.post("/api/analyze", files={"file": ("x.jpg", img_bytes(), "image/jpeg")}).json()
        assert j["demo"] is True and j["summary"]["total"] > 0


def test_cors_only_frontend_origin():
    with make_client(frontend_origins=("http://localhost:5173",)) as c:
        ok = c.options("/api/analyze", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"})
        bad = c.options("/api/analyze", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
        assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
        assert "access-control-allow-origin" not in bad.headers


def _exif_jpeg(make=None, size=(320, 180)):
    buf = io.BytesIO()
    exif = Image.Exif()
    if make:
        exif[271] = make
    Image.new("RGB", size, (90, 90, 90)).save(buf, "JPEG", exif=exif)
    return buf.getvalue()


def test_view_check_cctv_like():
    with make_client(detector=FakeDetector(n=8), low_conf_threshold=0.1) as c:
        j = c.post("/api/analyze", files={"file": ("lot.jpg", _exif_jpeg(), "image/jpeg")}).json()
        assert j["view_check"] == {"likely_cctv": True, "reasons": []}


@pytest.mark.parametrize("make,size,n,expected", [
    ("DJI", (320, 180), 8, "aerial_camera"),
    ("Apple", (320, 180), 8, "phone_camera"),
    (None, (180, 320), 8, "portrait"),
    (None, (320, 180), 3, "weak_detection"),
])
def test_view_check_flags(make, size, n, expected):
    with make_client(detector=FakeDetector(n=n), low_conf_threshold=0.1) as c:
        j = c.post("/api/analyze", files={"file": ("p.jpg", _exif_jpeg(make, size), "image/jpeg")}).json()
        assert j["view_check"]["likely_cctv"] is False
        assert expected in j["view_check"]["reasons"]
