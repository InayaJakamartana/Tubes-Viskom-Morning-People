# Parking Space Availability Detection: YOLO26m-OBB Web App

Course project: Tugas Besar Visi Komputer.
Team: Muhammad Zayyad Azizan (103012340211), Farrel Immanuel Pasaribu (103012340215), Inaya Sakina Jakamartana (103012340310).

## Goal

A website where the user uploads a photo of a parking lot or takes one with their camera. A YOLO26m-OBB model detects every parking stall and labels it as available or occupied. The site shows the annotated photo, a list of spot numbers by status, and a small dashboard for that photo.

Research question behind the model: do Oriented Bounding Boxes (OBB) beat Horizontal Bounding Boxes (HBB) on angled parking layouts, where horizontal boxes capture extra background and overlap neighboring stalls?

## Decisions already made (do not revisit without asking)

- Main model: **YOLO26m-OBB** (Ultralytics, `yolo26m-obb.pt`, DOTAv1-pretrained).
- Control model: **YOLO26m (HBB)**, replacing YOLOv8-Medium from the original proposal.
- Transformer comparison: **RF-DETR** (HBB only), replacing RT-DETR-ResNet50.
- Optional extra: Oriented R-CNN as a two-stage OBB reference.
- Rejected: Fast R-CNN (obsolete, horizontal only, needs external proposals).
- Classes stay at two: `0 = empty_spot`, `1 = occupied_spot`.
- **EV and disabled stall types are out of scope.** PKLot has no such labels. Do not add type filters, type dashboards or type classes.
- Camera input is a **snapshot capture**, processed exactly like an uploaded photo. No live video.
- The model runs in a **Python backend (FastAPI)**, not in the browser.
- The dashboard shows **only the current photo's results**. No database, no history, no trend charts. Uploaded images are processed in memory and not stored.
- Out of scope: reservation, pricing, walking time, maps, user accounts.
- **Data source (2026-12-09):** the original UFPR PKLot release (`PKLot.tar.gz`, 4.9 GB, CC BY 4.0), downloaded inside Colab. The Roboflow "PKLot 640" copy in `Data/` is **not used for OBB or evaluation**: its COCO labels are axis-aligned with empty `segmentation` (rotation lost), images are stretched to 640x640, and its train/valid/test share 96 days (leakage).
- **Training runs on Colab / Kaggle GPU**, not locally (local GPU: RTX 3050 Laptop, 4 GB). Everything Colab needs is in `colab/`.
- **UI language:** English and Bahasa Indonesia with a toggle in the header.
- **Hosting:** local only for now; FastAPI serves the built frontend on one port.
- **Status colors** (validated for color-vision deficiency): available `#16a34a`, occupied `#d97706`. Color is never the only cue: occupied stalls use a dashed outline, available a solid one, and every list/table shows the status as text.

## Product behavior

### Page states

1. **Idle:** no photo yet. The image panel shows an empty state with two actions: "Upload photo" and "Use camera". Filters, suggested spots and dashboard show placeholders (zeros or "No photo yet").
2. **Analyzing:** show a loading state on the image panel. Disable the inputs.
3. **Result:** the photo appears with detections drawn on it, and the filters, spot list and dashboard fill in.
4. **Error:** clear message with a retry button (unsupported file, file too large, backend unreachable, no stalls detected, camera permission denied).

The photo panel only appears after the user provides an image.

### Layout (based on the supplied UI reference)

- Left column: filter tabs, then the "Suggested spots" panel.
- Right column: the photo with overlays.
- Below: the dashboard cards.
- Keep the clean, light card style of the reference: rounded cards, soft shadows, black primary buttons, green for available and amber for occupied.

### Filters

Tabs with live counts: **Available (n)** and **Occupied (n)**. Selecting a tab filters the spot list and highlights only those stalls on the photo. A third "All" view is the default.

### Suggested spots

Only spot **numbers**, grouped by status. Example:

```
Available spots: 1, 2, 3, 4, 5
Occupied spots: 6, 7, 8
```

Nothing else per spot in this panel (no price, walk time, type or reserve button). Clicking a number highlights that stall on the photo, and clicking a stall on the photo highlights its number.

### Spot numbering rule

Numbers are assigned per photo from the detected stall centers: group stalls into rows by vertical position (cluster center-y with a tolerance of about half the median stall height), sort rows top to bottom, sort stalls inside each row left to right, then number 1..N. Numbers are independent between photos. Implement this in the backend so the API returns final ids.

### Photo overlay

- Draw the rotated box (four corners) for every detected stall, green = available, amber = occupied, with the spot number at the box center.
- Boxes of the currently selected filter are emphasized, the rest dimmed.
- The backend returns coordinates in original image pixels. The frontend scales them to the displayed size (use an SVG or canvas layer over the image, resize-safe).

### Dashboard (current photo only)

1. **Summary cards:** total spots, available, occupied.
2. **Lot occupancy:** percentage gauge, occupied / total (like the "Lot Occupancy" card in the reference).
3. **Available vs occupied chart:** donut or bar.
4. **Spot table:** number, status, confidence. Sortable. Low-confidence rows flagged.
5. **Analysis info:** inference time, image size, confidence threshold used, count of low-confidence spots.
6. **Actions:** download the annotated image, analyze another photo.

## System architecture

```
Browser (upload or camera snapshot)
   -> POST /api/analyze  (multipart image)
FastAPI backend
   -> decode + fix EXIF rotation -> YOLO26m-OBB -> post-process
   -> numbering -> JSON
Browser renders overlay, filters, spot list, dashboard
```

### Backend (FastAPI + Ultralytics)

- Load the model once at startup. Weights path from env var `MODEL_PATH` (default `models/best.pt`).
- Accept jpg, png, webp, max 10 MB. Reject anything else with a 4xx and a clear message.
- Apply EXIF orientation. Run inference with `conf` from env `CONF_THRESHOLD` (default 0.25, tune on the validation set).
- NMS handling is configurable (`USE_NMS_FREE`). Ultralytics supports NMS-free inference with `nms=False`; choose the default from the E2 evaluation results. Checked in Ultralytics 8.4.231: `nms=False` selects the one-to-one head; the default `nms=None` uses the one-to-many head **plus NMS** (also during validation inside training); `end2end=` is a deprecated alias.
- Do not write uploaded images to disk. Process in memory.
- Endpoints: `POST /api/analyze`, `GET /api/health`.
- Enable CORS only for the frontend origin.

Response schema:

```json
{
  "image": {"width": 1280, "height": 720},
  "spots": [
    {
      "id": 1,
      "status": "available",
      "confidence": 0.93,
      "polygon": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
    }
  ],
  "summary": {"total": 12, "available": 5, "occupied": 7, "occupancy_pct": 58.3},
  "available_ids": [1, 2, 3, 4, 5],
  "occupied_ids": [6, 7, 8, 9, 10, 11, 12],
  "inference_ms": 85,
  "conf_threshold": 0.25
}
```

`polygon` comes from `result.obb.xyxyxyxy` in original image pixels. Status maps from class: 0 -> `available`, 1 -> `occupied`.

### Frontend

- Suggested stack: React + TypeScript + Vite + Tailwind. Any equivalent is fine if the team prefers it.
- Camera: `navigator.mediaDevices.getUserMedia`, draw the frame to a canvas, export a JPEG blob, send to the same endpoint as an upload. Camera needs HTTPS or localhost. Prefer the rear camera on phones (`facingMode: "environment"`). Handle permission denied.
- Must work on desktop and mobile widths.
- Accessibility: keyboard-operable filter tabs, text labels in addition to color (do not rely on green/amber alone).

### Known limitation to show in the UI

The model is trained mostly on three fixed PKLot cameras. Photos from very different angles, lighting or lots may be less accurate. Show a short note under the result, and flag low-confidence spots.

## Model architecture (YOLO26m-OBB)

Standard Ultralytics three-stage layout, input 640x640x3 (we may use 1280):

1. **Backbone:** Stem, then Conv(s2) + C3k2 blocks producing P3 (stride 8), P4 (stride 16), P5 (stride 32), then SPPF (with residual) and C2PSA (spatial attention).
2. **Neck:** FPN top-down plus PAN bottom-up fusion, C3k2 after each merge. Outputs three scales.
3. **Head (per scale):** dual head, DFL-free.
   - One-to-many head: training only.
   - One-to-one head: used at inference, NMS-free (Top-K by score).
   - Each head has box (x, y, w, h), class scores (2 classes) and angle (theta) branches.
4. **Training extras:** ProgLoss, STAL, MuSGD optimizer.

Not verified: exact channel widths and repeats for the "m" scale. Get them with `model.info(detailed=True)` and the model YAML under `ultralytics/cfg/models/26/`.

Not verified: the proposal credits ProbIoU loss to the OBB model, but the YOLO26 paper describes a dedicated angle formulation with its own supervision. Check the actual OBB loss in the Ultralytics source before stating it in the report.

## Dataset notes: PKLot

- Original: 12,416 images, 1280x720, three cameras: UFPR04, UFPR05, PUCPR. About 695,900 labeled spaces. Captured every 5 minutes over about 30 days, sunny / cloudy / rainy.
- Original annotations are one XML file per image with a rotated rectangle and a contour per space plus an occupied flag. **Verified on 113 real XML files (2026-12-09):**
  `<parking id><space id occupied><rotatedRect><center x y/><size w h/><angle d/></rotatedRect><contour><point x y/>x4</contour></space></parking>`
  Archive layout: `PKLot/PKLot/<PUCPR|UFPR04|UFPR05>/<Sunny|Cloudy|Rainy>/<YYYY-MM-DD>/<timestamp>.{jpg,xml}` (plus `PKLot/PKLotSegmented/`, not used).
  Quirks: ~10% of spaces have no `occupied` attribute (dropped as unknown); some contours are empty (converter falls back to `rotatedRect`); at least one file sits in a folder whose date differs from its file name (day key = file name). Some PUCPR frames have almost every space unknown (e.g. 1 of 100 labeled); `make_splits.py` drops frames with < 90% of spaces labeled (`--min-labeled-frac`), 6 of 37 PUCPR frames in the sample.
- First task: inspect the Kaggle folders (`ammarnassanalhajali/pklot-dataset`). If labels are already `.txt` in YOLO detect format (center, w, h), the rotation is lost and OBB training is not possible from that copy. Then get the original XML from http://web.inf.ufpr.br/vri/parking-lot-database
- Occupancy values: 0 = vacant, 1 = occupied. Drop "unknown" spaces.
- PUCPR labels only about 100 of about 300 visible spaces. Unlabeled stalls look like background and hurt the empty class. Report per-camera metrics and consider excluding PUCPR from the main evaluation.
- Only three fixed viewpoints, so generalization claims need the extra datasets (CARPK / PUCPR+, Roboflow OBB set ~2,500 images).

## Label formats

OBB (Ultralytics YOLO-OBB), one line per object, coordinates normalized to 0-1:

```
class_index x1 y1 x2 y2 x3 y3 x4 y4
```

HBB (control model), the axis-aligned envelope of the same four corners:

```
class_index x_center y_center width height
```

Conversion plan: parse XML, take contour points, run `cv2.minAreaRect` then `cv2.boxPoints` to get four clean corners, normalize by image width and height, write OBB labels. Generate HBB labels from those corners so both models see identical objects. Visually check a sample of converted labels drawn on images before training.

## Train / val / test split rules

- Split **by day** (all frames from one day go to exactly one split), following the PKLot protocol. Never split randomly by image: neighboring frames are near-duplicates and will leak.
- For the generalization test, also hold out a whole camera (or day plus camera, the strictest scheme).
- Subsample to the project budget (about 5,000 PKLot images) by day and camera, not randomly.
- Fix and log the seed. Commit the split file lists in `data/splits/`.

## Experiments

All runs use the same data, split, seed and hyperparameters where applicable.

| ID | Model | Box type | Notes |
|----|-------|----------|-------|
| E1 | YOLO26m | HBB | control |
| E2 | YOLO26m-OBB | OBB | target model, the one deployed in the website |
| E3 | RF-DETR | HBB only | transformer benchmark, no OBB support |
| E4 | Oriented R-CNN (MMRotate) | OBB | optional |

Metrics: mAP@0.5, mAP@0.5:0.95, AP75 (stricter IoU is where OBB should help), per-class AP, per-camera results, latency, parameters. Evaluate YOLO26 with and without NMS and report both. Ablations: `imgsz` 640 vs 1280, with and without the extra datasets.

## Suggested repo layout

```
project.md
backend/
  app/
    main.py            # FastAPI app, /api/analyze, /api/health
    inference.py       # model loading, prediction, post-processing
    numbering.py       # row clustering + spot ids
    schemas.py         # pydantic response models
  models/              # best.pt (git-ignored)
  tests/
frontend/
  src/                 # UI: upload/camera, overlay, filters, spots, dashboard
configs/               # dataset YAMLs, hyperparameters
data/
  raw/                 # downloaded datasets (git-ignored)
  pklot_obb/           # converted OBB dataset (git-ignored)
  pklot_hbb/           # converted HBB dataset (git-ignored)
  splits/              # split file lists (committed; produced in Colab)
colab/                 # everything to upload to Google Drive for Colab
  PKLot_training.ipynb # the notebook (generated by build_notebook.py)
  pklot_common.py      # XML parsing shared by the scripts
  make_splits.py
  convert_pklot_xml.py
  draw_labels.py       # visual label check
  evaluate.py
runs/                  # training outputs (git-ignored; in Colab they go to Drive)
report/
```

Dataset YAML (`configs/pklot_obb.yaml`):

```yaml
path: data/pklot_obb
train: images/train
val: images/val
test: images/test
names:
  0: empty_spot
  1: occupied_spot
```

## Commands

```bash
pip install ultralytics fastapi uvicorn python-multipart pillow opencv-python

# E2: target model
yolo obb train model=yolo26m-obb.pt data=configs/pklot_obb.yaml imgsz=1280 epochs=100 batch=8 seed=0 project=runs name=e2_obb

# E1: control
yolo detect train model=yolo26m.pt data=configs/pklot_hbb.yaml imgsz=1280 epochs=100 batch=8 seed=0 project=runs name=e1_hbb

# Validate on the held-out test split
yolo obb val model=runs/e2_obb/weights/best.pt data=configs/pklot_obb.yaml split=test

# Run the backend
MODEL_PATH=backend/models/best.pt uvicorn app.main:app --reload --app-dir backend
```

Python inference (used inside `inference.py`):

```python
from ultralytics import YOLO
model = YOLO("backend/models/best.pt")
results = model.predict(image, conf=0.25, nms=False)
corners = results[0].obb.xyxyxyxy   # (N, 4, 2) pixel coordinates
cls = results[0].obb.cls            # 0 empty, 1 occupied
conf = results[0].obb.conf
```

## Build order

1. Inspect the dataset, write the XML-to-OBB converter, visually verify labels.
2. Make day-based splits, train E1 and E2, evaluate.
3. Backend: `/api/analyze` with the numbering rule and response schema, tested with sample images.
4. Frontend: page states, upload and camera snapshot, overlay.
5. Filters, suggested spots, dashboard.
6. Error handling, mobile layout, low-confidence flagging.
7. Remaining experiments (E3, optional E4) and the report.

## Rules for Claude Code

- Inspect real files before writing parsers or converters. Do not assume the XML or folder structure.
- Never use random image-level splits. Always split by day (and camera for the generalization test).
- Run a small smoke test (a few images, 1-2 epochs) before any long training run, and ask before starting a long run.
- Keep seeds, configs and split lists under version control.
- Do not commit datasets, weights or `runs/`.
- Stay within the scope above. Do not add stall types, reservation, pricing, maps, accounts, history or a database unless the team asks.
- Do not store or log uploaded images.
- Do not state numbers or claims in the report that were not produced by our own runs or checked against a source.
- Ultralytics YOLO is AGPL-3.0: fine for coursework, flag it if we ever consider commercial use.
- Check the Kaggle dataset license before redistributing anything derived from it.

## Open questions / TODO

- [x] Inspect the Kaggle PKLot folder structure and annotation format (Roboflow COCO copy, rotation lost: see Decisions).
- [x] Confirm the XML schema and write `convert_pklot_xml.py` (now in `colab/`).
- [ ] Run the Colab notebook: visually check labels, smoke test, E1 + E2, evaluation. Commit `data/splits/`.
- [ ] Decide how to treat PUCPR (exclude, mask or report separately).
- [ ] Decide the held-out camera for the generalization test.
- [ ] Obtain and convert CARPK / PUCPR+ and the Roboflow OBB set.
- [ ] Confirm GPU budget for `imgsz=1280`.
- [ ] Verify the OBB loss used by YOLO26 (ProbIoU vs dedicated angle loss).
- [ ] Choose the default confidence threshold and NMS-free setting from validation results.
- [ ] Decide where to host the backend and frontend.
