# ParkSpot: Parking Space Availability Detection (YOLO26m-OBB)

Tugas Besar Visi Komputer. Upload a parking-lot photo (or take one with the camera); a YOLO26m-OBB model
detects every stall and marks it available or occupied. Design decisions and scope: [project.md](project.md).

```
backend/    FastAPI + Ultralytics (POST /api/analyze, GET /api/health)
frontend/   React + TypeScript + Vite + Tailwind (EN / ID)
colab/      everything for training in Google Colab: see colab/README.md
configs/    dataset YAMLs
data/splits/ committed split lists (produced in Colab)
```

## Run the website locally (Windows, PowerShell)

One-time setup, from the repo root:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r backend\requirements.txt
cd frontend; npm install; npm run build; cd ..
```

Put the trained weights at `backend\models\best.pt` (from Colab, step 8), then:

```powershell
.venv\Scripts\python -m uvicorn app.main:app --app-dir backend --port 8000
```

Open <http://localhost:8000>. FastAPI serves the built frontend and the API on one port.

**No trained model yet?** Start with synthetic boxes to try the interface. The page shows a "Demo mode" banner, and these are not real detections:

```powershell
$env:DEMO_MODE = "1"; .venv\Scripts\python -m uvicorn app.main:app --app-dir backend --port 8000
```

### Frontend development (hot reload)

```powershell
.venv\Scripts\python -m uvicorn app.main:app --app-dir backend --reload --port 8000   # terminal 1
cd frontend; npm run dev                                                              # terminal 2
```

Open <http://localhost:5173> (Vite proxies `/api` to port 8000).

### Phone camera

The browser only allows the camera on `https://` or `localhost`. On a phone in the same Wi-Fi, `http://<laptop-ip>:8000`
works for uploads but the camera button reports that HTTPS is required.

## Backend settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PATH` | `backend/models/best.pt` | trained weights (OBB; an HBB model also works, boxes become 4-corner polygons) |
| `CONF_THRESHOLD` | `0.25` | detection confidence threshold; tune on the validation split |
| `LOW_CONF_THRESHOLD` | `0.5` | spots below this are flagged "low confidence" |
| `USE_NMS_FREE` | `0` | `1` = YOLO26 one-to-one head (no NMS); `0` = NMS (default, chosen from the E5 evaluation) |
| `NMS_IOU` | `0.5` | NMS overlap threshold; lower removes more stacked boxes |
| `AGNOSTIC_NMS` | `1` | NMS across both classes, so one stall cannot get an empty and an occupied box |
| `IMGSZ` | model's training size | inference size, e.g. `1280` |
| `DEVICE` | auto | `cpu`, `0` (GPU) … |
| `MAX_UPLOAD_MB` | `10` | upload limit |
| `FRONTEND_ORIGIN` | `http://localhost:5173,http://127.0.0.1:5173` | CORS origins (comma-separated) |
| `DEMO_MODE` | `0` | synthetic boxes, for UI work without weights |

Uploaded images are processed in memory only. They are never written to disk or logged.

## Tests

```powershell
.venv\Scripts\python -m pytest backend\tests -q
cd frontend; npm run typecheck
```

## Training

See [colab/README.md](colab/README.md). Short version: upload `colab/` to Google Drive, open
`PKLot_training.ipynb` in Colab with a GPU, run the cells in order.

## Licenses

- PKLot: CC BY 4.0. Cite Almeida et al., *PKLot – A robust dataset for parking lot classification*, ESWA 42(11), 2015.
- Ultralytics YOLO: AGPL-3.0. Fine for coursework; flag it before any commercial use.
