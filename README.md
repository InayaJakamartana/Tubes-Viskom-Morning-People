# ParkSpot: Parking Space Availability Detection

Tugas Besar Visi Komputer. Upload a photo of a parking lot or take one with the camera. A YOLO26s-OBB model
detects the parking stalls and marks each one available or occupied.

The website shows:

- the annotated photo, with a rotated box on each stall
- numbered spots, filtered by All / Available / Occupied
- a dashboard for that photo, with a download of the annotated image
- 12 sample CCTV frames to try without your own photo
- a hint when a photo does not look like a CCTV view
- an English / Bahasa Indonesia toggle

## Run it locally (Windows, PowerShell)

You need Python 3.11 and Node.js. The trained weights are included in the repo, so there is nothing to download
separately.

One-time setup, from the repo root:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r backend\requirements.txt
cd frontend; npm install; npm run build; cd ..
```

Start the server:

```powershell
.venv\Scripts\python -m uvicorn app.main:app --app-dir backend --port 8000
```

Open <http://localhost:8000>. One server provides both the website and the API. Press `Ctrl+C` to stop it.

Run `npm run build` again after changing anything in `frontend/`.

### Frontend development (hot reload)

```powershell
.venv\Scripts\python -m uvicorn app.main:app --app-dir backend --reload --port 8000   # terminal 1
cd frontend; npm run dev                                                              # terminal 2
```

Open <http://localhost:5173>. Vite forwards `/api` to port 8000.

### From a phone on the same Wi-Fi

Add `--host 0.0.0.0` to the server command, then open `http://<laptop-ip>:8000` on the phone. Anyone on that network
can then reach the server. Photo upload works, but the in-page camera needs HTTPS or `localhost`.

## Model

The website uses one set of weights, `backend/models/best.pt`: a YOLO26s model with rotated boxes (OBB), trained
at 1280 px. It loads by default, with no settings needed.

## How well it works

Measured with NMS at 1280 px:

| Test set | Images | mAP50 | Recall |
|---|---|---|---|
| Training cameras, unseen days | 677 | 0.990 | 0.997 |
| Two CNRPark-EXT cameras never trained on | 600 | 0.981 | 0.977 |
| ACPDS photos of unseen lots | 27 | 0.811 | 0.764 |

Expect it to miss stalls in new lots. Top-down drone photos are likely to fail, because
the training data has no straight-down views. Full results and limitations are in [project_notes.md](project_notes.md).

## API

- `GET /api/health`: whether a model is loaded, and which one.
- `POST /api/analyze`: multipart field `file` (JPG, PNG or WEBP). Returns each spot's number, status, confidence and
  four-corner polygon, plus a summary.

Uploaded images are processed in memory only. They are never written to disk or logged.

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PATH` | `backend/models/best.pt` | weights to load (rotated or horizontal boxes) |
| `CONF_THRESHOLD` | `0.25` | detection confidence threshold (not tuned yet) |
| `LOW_CONF_THRESHOLD` | `0.5` | spots below this are flagged "low confidence" |
| `IMGSZ` | the model's training size | inference size |
| `USE_NMS_FREE` | `0` | `1` = YOLO26 one-to-one head, without NMS |
| `NMS_IOU` | `0.5` | NMS overlap threshold; lower removes more stacked boxes |
| `AGNOSTIC_NMS` | `1` | NMS across both classes, so one stall cannot be both empty and occupied |
| `DEVICE` | auto | `cpu`, `0` (GPU), ... |
| `MAX_UPLOAD_MB` | `10` | upload limit |
| `FRONTEND_ORIGIN` | `http://localhost:5173,http://127.0.0.1:5173` | allowed CORS origins, comma-separated |
| `FRONTEND_DIST` | `frontend/dist` | built website to serve |
| `DEMO_MODE` | `0` | `1` = made-up boxes for interface work, not real detections |

## Tests

```powershell
.venv\Scripts\python -m pytest backend\tests -q
npm --prefix frontend run typecheck
```

## Dataset

The datasets are not in this repo. The training notebook downloads them inside Google Colab.

| Source | Contents | Where the notebook gets it |
|---|---|---|
| MetaPKLot | PKLot (3 cameras) and CNRPark-EXT (9 cameras) with COCO annotations | Hugging Face dataset [`DSBD-Research/MetaPKLot-Dataset`](https://huggingface.co/datasets/DSBD-Research/MetaPKLot-Dataset) |
| ACPDS | pole-mounted photos with 4-point stall outlines ([code](https://github.com/martin-marek/parking-space-occupancy)) | [zip download](https://pub-e8bbdcbe8f6243b2a9933704a9b1d8bc.r2.dev/parking%2Frois_gopro.zip) |

### How it is built

1. The notebook downloads the ACPDS zip with `wget` and unzips it.
2. `colab_v2/merge_datasets.py --download` fetches the MetaPKLot files it needs from Hugging Face, using
   `huggingface_hub`.
3. The same script converts both sources to two classes (`empty_spot`, `occupied_spot`) with rotated-box labels
   (`--format obb`), crops MetaPKLot frames to the region where all stalls are labeled, and stores images at a
   maximum side of 1280 px.
4. `colab_v2/check_labels.py` draws the labels on sample images so they can be checked by eye before training.
5. The converted dataset is cached as a zip in `viskom_tubes/cache/` on Google Drive. Later sessions restore it
   instead of downloading again.

### Splits (seed 0, never random by image)

- MetaPKLot: 900 frames per PKLot camera and 300 per CNRPark-EXT camera, spread evenly over time. Whole days go to
  train, validation or test (about 70/15/15).
- CNRPark-EXT cameras 3 and 8 are never trained on; they are a test set of unseen cameras.
- ACPDS keeps its own train, validation and test photos. Train photos are repeated 3 times.

## Training

```
backend/    FastAPI + Ultralytics
frontend/   React + TypeScript + Vite + Tailwind
colab_v2/   dataset merge, training notebooks and evaluation (Google Colab)
```

1. Open `colab_v2/Parking_e6_obb.ipynb` in Colab with a GPU. It trains the website's model.
2. In the Colab file sidebar, upload `merge_datasets.py`, `check_labels.py` and `eval_sets.py` from `colab_v2/` to
   `/content`.
3. Run the cells in order and allow access to Google Drive when asked. This includes getting the dataset. The cache,
   training runs and outputs are saved in `viskom_tubes/` on your Drive.

The notebook is generated by `colab_v2/build_notebook.py`.

## Licenses

- PKLot: CC BY 4.0. Cite Almeida et al., *PKLot – A robust dataset for parking lot classification*, ESWA 42(11), 2015.
- CNRPark-EXT: ODbL v1.0.
- ACPDS: data license not stated; coursework use only, no redistribution.
- Ultralytics YOLO: AGPL-3.0. Fine for coursework; flag it before any commercial use.
