# Parking Space Availability Detection: Lightweight YOLO Web App (any parking lot photo)

> **Project plan and notes in one file (updated 2026-12-16).** The website uses E6 (YOLO26s-OBB). Testing on our own
> photos is next. The phase-1 proposal (PKLot-only, RF-DETR, Oriented R-CNN) is discarded. Items marked **[OPEN]** are
> questions. "Measured" means our own run produced the number.

Course project: Tugas Besar Visi Komputer.
Team: Muhammad Zayyad Azizan (103012340211), Farrel Immanuel Pasaribu (103012340215), Inaya Sakina Jakamartana (103012340310).

## Goal

A website where the user uploads a photo of a parking lot or picks a sample photo. A lightweight YOLO model detects
every parking stall in the photo and labels it available or occupied. The site shows the annotated photo, a list of spot
numbers by status, and a small dashboard for that photo.

Two aims drive every decision below:

1. **Work on any parking lot photo**, not only the cameras the model was trained on.
2. **Train fast with a lightweight model** (small YOLO, fine-tuned from pretrained weights).

"Any" is a target, not a guarantee. Success is measured on lots the model has never seen (see Evaluation). The product
keeps a visible limitation note.

## What we learned in phase 1 (measured, our own runs and checks)

Phase 1 trained YOLO26m-OBB (E2) and YOLO26m HBB (E1) on about 5,000 frames of the original PKLot (day-based splits,
imgsz 1280, 100 epochs, Colab T4). Test split, subset `all`, from `outputs/eval/summary.csv` on Drive:

| Model | NMS mode | mAP50 | mAP50-95 | AP75 |
|---|---|---|---|---|
| E2 OBB | NMS-free | 0.989 | 0.943 | 0.983 |
| E2 OBB | with NMS | 0.989 | 0.946 | 0.979 |
| E1 HBB | NMS-free | 0.990 | 0.958 | 0.990 |
| E1 HBB | with NMS | 0.990 | 0.961 | 0.990 |

Caveats for the report: OBB and HBB mAP are computed with different IoU definitions and are not directly comparable;
the test frames come from the same three cameras as training (different days). The weakest camera for OBB was UFPR04
(mAP50-95 0.79). Phase-1 code and split lists are no longer in the repo; they are in git history (commit `d9fd477`).

Findings that change the project:

- **PKLot labels only a fixed subset of the stalls in each camera's view.** In 9 sampled frames, ground truth had 100
  (PUCPR), 28 (UFPR04) and 40 (UFPR05) boxes, while many more parked cars and empty stalls are visible and unlabeled.
  The model learned to ignore unlabeled areas. Standard mAP does not penalize this, so the 0.99 scores hide it.
- **The model does not transfer to other views.** On a parking-deck photo it found 1 stall at 40% confidence (about 30
  visible). On a top-down drone photo it found 0 stalls at the default threshold and 0 at confidence 0.01 (imgsz 1280);
  at imgsz 1920 it found 10 boxes at confidence 0.01, mostly wrong. Lowering the threshold does not fix it.
  On a PKLot photo in the app it found only 75 stalls and missed many empty ones.
- Cause: three fixed, elevated cameras plus partial labels. Model size is not the bottleneck; data diversity is.

## Decisions

Kept from phase 1:

- Classes stay at two: `0 = empty_spot`, `1 = occupied_spot`.
- EV and disabled stall types are out of scope.
- No camera feature (dropped 2026-12-16; phase 1 had planned a snapshot). The input is an uploaded or sample photo; on a phone
  the file picker may offer the camera. No live video.
- The model runs in a Python backend (FastAPI), not in the browser.
- The dashboard shows only the current photo. No database, history or trends. Uploaded images are processed in memory and never stored or logged.
- Out of scope: reservation, pricing, walking time, maps, user accounts.
- UI languages: English and Bahasa Indonesia with a toggle. Hosting: local only for now.
- Status colors: available `#16a34a`, occupied `#d97706`. Color is never the only cue (dashed outline for occupied, text labels everywhere).
- Training runs on Colab; the data pipeline lives in `colab_v2/` (the phase-1 `colab/` folder was removed).

Changed (approved: the team restarted the project around the two aims above):

- **Main model: YOLO26s, COCO-pretrained, fine-tuned. The website uses the rotated-box version, E6 (`yolo26s-obb`).**
  Smaller and faster to train than YOLO26m, and COCO pretraining means it already knows cars and scenes. YOLO26n is the
  lighter fallback if latency matters. The API returns four-corner polygons for either box type.
- **Phase 2 started with horizontal boxes (E5)** because the bottleneck was data diversity, not box type: HBB lets one
  simple converter merge all three datasets, and phase 1 gave no evidence that OBB was better. The known cost was loose,
  overlapping boxes on oblique cameras, which E6 was trained to fix.
- **Training data: a merge of several parking datasets**, with PKLot as a minority share. See Data.
- **OBB vs HBB** is compared twice: phase 1 (PKLot, same-camera test, with the caveats above) and E5 vs E6 on the merged
  data (see "E5 vs E6 on the same yardstick").
- **RF-DETR and Oriented R-CNN are dropped** with the rest of the original proposal.
- **Why restart instead of patching phase 1:** it scored about 0.99 mAP50 and still failed on real photos. The problem was
  the data, so a bigger model or a lower threshold would not fix it. That meant new datasets, a new converter and new splits.
- **Why crop PKLot to the labeled region:** unlabeled stalls inside the image are taught as background, which caused the
  missed empty stalls.
- **Why hold out whole cameras and lots:** splitting by day on one camera only shows the model works on that view.
- **Why datasets are processed in Colab:** local storage is short. Only small outputs are saved to Drive.
- Local GPU (RTX 3050 Laptop, 4 GB) is used for dataset checks, smoke tests and zero-shot comparisons. Long training stays on Colab.

## Evaluation (defines "works on any lot")

Separate test sets, never mixed (`colab_v2/eval_sets.py`, each with and without NMS):

1. **val / test_days:** held-out days from the training cameras. Shows the model works at all, not that it generalizes.
2. **test_cnr_holdout:** CNRPark-EXT cameras 3 and 8, never trained on (unseen cameras, 600 frames).
3. **test_acpds:** the 27 ACPDS test photos (unseen lots, varied oblique and near-top-down views).
4. **Team test photos:** 15 to 20 photos from different lots, angles (drone, high corner, street level, parking deck),
   lighting and weather. Never used for training or threshold tuning. Reviewed by eye with a fixed rubric per photo:
   stalls found, stalls missed, wrong status. Only numbers we count ourselves go in the report. **Not collected yet.**
5. **Zero-shot bake-off (optional, no training):** pretrained YOLO26s car detector, YOLO-World small, and the phase-1 E2
   model on the team photos. Useful if the merged model still fails on top-down views.
6. Metrics: mAP50, mAP50-95, per-class AP50, precision, recall, latency, parameter count.

Known evaluation caveat: CNRPark-EXT labels only a fixed set of stalls, so correct detections of unlabeled cars count as
false positives (camera 3 has an unlabeled top row). Read precision there with care and rely on recall and a visual check.

## Data

Rules for every dataset we add:

- **Label coverage check first:** draw its labels over sample images (`colab_v2/check_labels.py`) and confirm that the
  boxes sit on stalls. A dataset that labels only some stalls teaches the model to ignore stalls (as PKLot did).
- **License recorded** in `data/SOURCES.md` before use (still to be written). No redistribution of anything we have not checked.
- **Split by day, camera or lot**, never random by image.
- Class mapping to `empty_spot` / `occupied_spot`. HBB format (E5): rotated or quad labels become their axis-aligned
  envelope. OBB format (E6, the website model): the stall's 4 corners are kept.
- Merged result is cached on Drive so Colab sessions restart quickly. Datasets are downloaded in Colab, not locally.

### Datasets in use (checked 2026-12-13 by reading real annotation files and previews)

| Source | What it gives us | Licence | Notes |
|---|---|---|---|
| MetaPKLot (HF `DSBD-Research/MetaPKLot-Dataset`) | PKLot (3 cameras) and CNRPark-EXT (9 cameras) with COCO annotations, 16,476 frames | PKLot CC BY 4.0, CNRPark-EXT ODbL v1.0 | Each frame has `annotationsRectangle`, the region where all stalls are labeled; we crop to it. PUCPR then has 195 labeled stalls per frame. CNR labels only a fixed set of stalls per camera. |
| ACPDS (Marek, pole-mounted action camera) | 231 train / 35 valid / 27 test photos, 4-point stall quads, varied oblique views | Code MIT, data licence not stated: coursework only, no redistribution | Not aerial. Normalized coordinates, True = occupied. |

Rejected after checking: CARPK (cars only, no empty stalls), APKLOT and ParkSeg12k (segment parking areas, not stalls),
Hugging Face "UniqueData/TrainingDataPro" (paid samples).

Unverified: SNU-SPS (no download link found); Roboflow Universe overhead or drone sets (pages returned HTTP 403);
the official cnrpark.it page (TLS error, ODbL taken from two third-party pages). **There is still no verified true
top-down drone stall dataset.** If drone photos matter, options are own labeled photos or pseudo-labeling with a large
zero-shot model.

Sources: [PKLot paper](https://ar5iv.labs.arxiv.org/html/2107.12207),
[cross-dataset study](https://arxiv.org/html/2309.16495v1),
[ACPDS code](https://github.com/martin-marek/parking-space-occupancy).

### Split recipe (implemented in `colab_v2/merge_datasets.py`, seed 0)

- MetaPKLot cameras: frames thinned evenly in time (PKLot 900 per camera, CNR 300 per camera), then whole days go to
  train / val / test_days (about 70/15/15).
- CNRPark-EXT cameras 3 and 8: test only (`test_cnr_holdout`). The choice of cameras is arbitrary and can be changed.
- ACPDS: train to train (each image repeated 3 times), valid to val, test to `test_acpds`.
- Result (measured from `stats.json`), labels checked by eye on a montage before training:

| Split | Images | Boxes |
|---|---|---|
| train | 3,693 (4,155 list lines) | 239,430 (119,104 empty, 120,326 occupied) |
| val | 696 | 54,477 |
| test_days | 677 | 51,415 |
| test_cnr_holdout | 600 | 23,400 |
| test_acpds | 27 | 1,490 |


- Not applied yet: MetaPKLot `removed_images` and non-working-day lists (format not checked).

If public data is not enough, label 50 to 100 of our own photos from lots where the model fails, after the first round.

### PKLot notes (verified on real files, 2026-12-09)

- Archive layout: `PKLot/PKLot/<PUCPR|UFPR04|UFPR05>/<Sunny|Cloudy|Rainy>/<YYYY-MM-DD>/<timestamp>.{jpg,xml}`.
- XML: `<parking id><space id occupied><rotatedRect><center/><size/><angle/></rotatedRect><contour>4 points</contour></space></parking>`.
- Quirks: about 10% of spaces lack `occupied` (dropped); some contours are empty (fallback to `rotatedRect`); one folder
  date differs from its file name (day key = file name); some PUCPR frames have almost no labeled spaces
  (`make_splits.py` drops frames below 90% labeled).
- The Roboflow "PKLot 640" copy in `Data/` is not used: rotation lost, images stretched to 640x640, and its splits share days (leakage).

## Product behavior (as built, 2026-12-16)

### Page states

1. **Idle:** "Upload photo" button (or drag and drop), and under it "Try a sample photo", which opens a picker with the
   12 test-split frames in `frontend/public/samples/` (each tagged "New camera" for the held-out CNR cameras or "New day").
2. **Analyzing:** loading state, inputs disabled.
3. **Result:** annotated photo, filters, spot list, dashboard. For a sample photo, a caption shows its camera and weather
   with "Choose another sample". When the API's `view_check` says the photo does not look like a CCTV view, an amber
   notice above the photo says detection may not be optimal and lists the reasons (drone camera, phone camera,
   portrait photo, weak detection).
4. **Error:** clear message with retry (unsupported file, too large, backend unreachable, nothing detected, sample photo
   could not be loaded).

### Filters, spots, overlay, dashboard

Tabs All / Available (n) / Occupied (n); spot numbers grouped by status. SVG overlay scaled from original image pixels:
solid outline for available, dashed for occupied. Selecting a stall (click its number, or click it on the photo) dims
the rest of the photo and keeps the stall at full brightness, with its outline and a label (stall number, status,
confidence). The spotlight glides between stalls, hovering a number previews the stall, and the photo scrolls to an
off-screen stall. Reduced-motion settings turn the animations off. Dashboard: summary cards ("Stalls found"),
occupancy, available vs occupied bar, sortable stall table with low-confidence flag, analysis info, download annotated
image, analyze another photo.

### Numbering rule

Row clustering by center-y (tolerance about half the median stall height), rows top to bottom, left to right inside a row,
numbers 1..N per photo, assigned in the backend.

### UI wording changes (done)

- The "nothing detected" error no longer blames the user: "The model did not recognize a parking lot in this photo."
- The limitation note says unusual views (night, fisheye, very unusual angles) can fail completely.
- "Total spots" is now "Stalls found", since it counts stalls the model found, not every stall in the lot.

## System architecture

```
Browser (upload or sample photo) -> POST /api/analyze (multipart image)
FastAPI -> decode, read EXIF camera maker, EXIF fix -> YOLO (OBB or HBB) -> class-agnostic NMS -> numbering
        -> view check -> JSON
Browser renders overlay, filters, spot list, dashboard
```

- Default model: `backend/models/best.pt`, which is E6, run at its training size of
  1280 px. It is the only weights file in the repo; E5 is in git history (commit `2d82a6f`). The backend supports both OBB and HBB weights; HBB boxes become four-corner polygons.
- `MODEL_PATH`, `CONF_THRESHOLD`, `LOW_CONF_THRESHOLD`, `USE_NMS_FREE`, `NMS_IOU`, `AGNOSTIC_NMS`, `IMGSZ`, `DEVICE`,
  `MAX_UPLOAD_MB`, `FRONTEND_ORIGIN`, `FRONTEND_DIST`, `DEMO_MODE` are documented in `README.md`.
- The backend serves the built frontend (`frontend/dist`) at `/`, including the sample photos at `/samples/`.
- Backend tests: 29 pass (2026-12-16).
- **Confidence threshold and inference size [OPEN]:** the default 0.25 has never been tuned. Choose both on the
  validation split of the new merged data, not on the test photos.
- Response schema: `image`, `spots[{id,status,confidence,low_confidence,polygon}]`, `summary`, `available_ids`,
  `occupied_ids`, `inference_ms`, `conf_threshold`, `low_conf_threshold`, `nms_free`, `model`, `demo`, and
  `view_check{likely_cctv,reasons}`.

## Experiments

| ID | Model | Data | Purpose | Status |
|---|---|---|---|---|
| E1 | YOLO26m HBB | PKLot (5k frames) | phase 1 control | done, discarded approach |
| E2 | YOLO26m-OBB | PKLot (5k frames) | phase 1 target | done, discarded approach |
| E5 | YOLO26s HBB | merged (PKLot + CNRPark-EXT + ACPDS) | **new main model** | trained 2026-12-13, evaluated (see Results) |
| E6 | YOLO26s-OBB, imgsz 1280 | merged, same splits and seed | rotated boxes for angled CCTV rows | trained 2026-12-14, evaluated (see Results of E6) |
| E7 | YOLO26n HBB | merged | lighter comparison | planned, optional |
| E8 | best of E5/E6 | merged + PLds and/or own labeled photos | more CCTV viewpoints | planned, if needed |

All runs: same splits and seed (0). The split code and settings are committed (`colab_v2/merge_datasets.py`, `build_notebook.py`); the split lists are rebuilt from them in Colab and are not in the repo. Ablations: `imgsz`, with and without PKLot.

## Training (fast)

- E5: fine-tune from COCO-pretrained `yolo26s.pt`, 40 epochs (patience 15), imgsz 960, batch 16, close_mosaic 5, cosine LR, seed 0. E6 settings are under "E6 setup" below.
- Smoke test first (1 epoch on 2% of the data, passed). Ask the team before any long run.
- Colab notebook `colab_v2/Parking_v2_training.ipynb`, generated by `colab_v2/build_notebook.py`. Checkpoints and results go
  to Drive; resume with the resume cell after a disconnect. The converted dataset is cached on Drive.

### E6 setup: rotated boxes (2026-12-14)

Why: on angled CCTV rows E5's horizontal boxes become large and overlap, and the unseen-camera mAP50-95 is 0.55 (boxes do not line up). Rotated boxes fit an angled stall; 1280 px helps the small far stalls.

- `colab_v2/merge_datasets.py --format obb` writes `cls x1 y1 x2 y2 x3 y3 x4 y4` (normalized). Corners come from the stall's 4-point segmentation when present, else its rotated rectangle, else the bbox. Same keep rule and the same splits as HBB (checked on synthetic data: identical split and box counts in both formats).
- `check_labels.py` draws the rotated polygons, so the montage shows whether they sit on the stalls.
- Notebook `colab_v2/Parking_e6_obb.ipynb` (from `build_notebook.py`, which now writes both E5 and E6): `yolo26s-obb.pt`, imgsz 1280, 30 epochs, patience 10, batch 8, rotation augmentation 15 degrees, scale 0.6, close_mosaic 5, cosine LR, seed 0. Data in `/content/data_obb`, Drive cache `dataset_v2_900_300_camera3-camera8_obb.zip`, run name `e6_obb`.
- Estimated time on a T4: about 3 to 3.5 hours (estimate from E5's 206 s per epoch, scaled for 1280 px; not measured).
- Compare with E5 on the same four test sets with `eval_sets.py` at imgsz 1280. Main numbers to watch: `test_cnr_holdout` mAP50-95 and `test_acpds` recall.

### Results of E6 (measured, 2026-12-14)

Trained all 30 epochs (no early stop) in 14,220 s (about 3 h 57 min) on a Colab T4, imgsz 1280, batch 8. Final val mAP50 0.990, mAP50-95 0.901, still rising slightly at epoch 30. 10.52M parameters. Weights: `runs/e6_obb/weights/best.pt`, copied to `outputs/best_e6_obb.pt` on Drive. A resume cell was started by mistake after training had finished; it was stopped, and nothing in `runs/e6_obb` changed after 15:34 UTC (checked on Drive). Evaluation by `colab_v2/eval_sets.py` at imgsz 1280:

| Test set | Images | NMS mode | mAP50 | mAP50-95 | Precision | Recall | AP50 empty | AP50 occupied |
|---|---|---|---|---|---|---|---|---|
| val | 696 | NMS-free | 0.9878 | 0.8891 | 0.9807 | 0.9702 | 0.9866 | 0.9889 |
| val | 696 | NMS | 0.9896 | 0.9019 | 0.9893 | 0.9844 | 0.9895 | 0.9896 |
| test_days | 677 | NMS-free | 0.9896 | 0.8808 | 0.9860 | 0.9885 | 0.9894 | 0.9898 |
| test_days | 677 | NMS | 0.9900 | 0.8896 | 0.9982 | 0.9971 | 0.9900 | 0.9899 |
| test_cnr_holdout | 600 | NMS-free | 0.9778 | 0.4487 | 0.9606 | 0.9623 | 0.9705 | 0.9850 |
| test_cnr_holdout | 600 | NMS | 0.9809 | 0.4502 | 0.9674 | 0.9774 | 0.9761 | 0.9857 |
| test_acpds | 27 | NMS-free | 0.7825 | 0.5033 | 0.8284 | 0.7301 | 0.7743 | 0.7907 |
| test_acpds | 27 | NMS | 0.8113 | 0.5214 | 0.8519 | 0.7640 | 0.8031 | 0.8195 |

E6 vs E5, both with NMS:
- **mAP50 is about the same**: val 0.990 vs 0.989, test_days 0.990 vs 0.990, unseen CNR cameras 0.981 vs 0.982, ACPDS 0.811 vs 0.842 (lower, but 27 photos).
- **Recall on unseen data is a little higher**: unseen CNR cameras 0.977 vs 0.963, ACPDS 0.764 vs 0.750. Precision on unseen CNR cameras 0.967 vs 0.957.
- **ACPDS by class**: empty stalls better (AP50 0.803 vs 0.781), occupied worse (0.820 vs 0.902). With 27 photos these differences are within noise.
- **mAP50-95 is lower everywhere** (e.g. unseen CNR cameras 0.450 vs 0.551), but it is **not comparable**: E6 is scored with rotated-box IoU against rotated labels, E5 with axis-aligned IoU against axis-aligned labels.
- Speed in validation mode: 31 to 50 ms per image at 1280 px (E5: about 17 to 30 ms at 960). Not a deployment benchmark.

Conclusion so far: the standard metrics do not show a clear win for E6. They cannot show the problem E6 was meant to fix (large, overlapping axis-aligned boxes on angled rows), because each model is scored against labels of its own box type. The deciding check is visual, E5 vs E6 on the same angled CCTV photos.

### E5 vs E6 on the same yardstick (measured locally, 2026-12-14)

To compare box fit fairly, both models were scored against the same thing: the true 4-corner stall outlines from the MetaPKLot labels (polygon IoU, one-to-one greedy matching). Run on CPU through the backend's own detector with the website settings (NMS, IoU 0.5, class-agnostic, conf 0.25; E5 at 960 px, E6 at 1280 px). Frames: the 12 website samples plus every 10th frame of `test_cnr_holdout` (60) and `test_days` (68), all from the test splits. Only labeled stalls are scored (CNRPark-EXT labels a subset, and full frames contain unlabeled stalls, so extra boxes are not counted as errors).

| Set | Model | Labeled stalls | Recall at IoU 0.5 | Mean best IoU | Overlapping box pairs per frame | CPU ms per image |
|---|---|---|---|---|---|---|
| 12 samples | E5 | 644 | 0.911 | 0.699 | 8.0 | 155 |
| 12 samples | E6 | 644 | **0.989** | **0.769** | **0.25** | 290 |
| test_cnr_holdout (60) | E5 | 2,340 | 0.963 | 0.692 | 2.57 | 157 |
| test_cnr_holdout (60) | E6 | 2,340 | 0.958 | 0.703 | **0.20** | 291 |
| test_days (68) | E5 | 5,253 | 0.919 | 0.697 | 10.49 | 139 |
| test_days (68) | E6 | 5,253 | **0.983** | **0.778** | **0.25** | 291 |

"Overlapping pairs" counts predicted boxes that overlap each other at IoU above 0.2. Status (available vs occupied) was correct for 99.9 to 100% of matched stalls with both models.

Findings:
- **Box fit:** E6's boxes fit the real stalls better: mean IoU 0.77 to 0.78 vs 0.70 on the samples and on unseen days. On the unseen cameras the gain is small (0.703 vs 0.692) and recall is the same (0.958 vs 0.963).
- **Overlap:** overlapping boxes almost disappear, from 8 to 10 pairs per frame down to about 0.25. This is the CCTV problem E6 was meant to fix.
- **Angled views (by eye):** on PKLot UFPR04 and CNR camera 1, E5 draws large axis-aligned boxes that cover two or three stalls, while E6's rotated boxes follow the stall lines. On CNR camera 1, E6 also finds more stalls in the far rows (54 boxes vs 47; 35 labeled).
- **Cost:** about twice the CPU time per image (about 290 ms vs 150 ms), still under a third of a second.

Decision (2026-12-14): the website now uses E6. `best_e6_obb.pt` was copied to `backend/models/best.pt` (the default `MODEL_PATH`), so the server runs E6 at its training size of 1280 px with NMS, IoU 0.5 and class-agnostic NMS, with no env settings needed. Checked through the API: all boxes come back rotated, 0.27 to 0.35 s per image on CPU. E5 was removed from `backend/models/` afterwards; to go back, restore `best_e5_s.pt` from git history (commit `2d82a6f`) and set `MODEL_PATH` to it, with `IMGSZ=960`.

### Backend change: class-agnostic NMS (2026-12-14)

E5 duplicates on CCTV photos came from NMS running per class at IoU 0.7, so an "empty" and an "occupied" box could both survive on one stall. The backend now defaults to NMS (`USE_NMS_FREE=0`), IoU 0.5 (`NMS_IOU`) and class-agnostic (`AGNOSTIC_NMS=1`). Backend tests pass (19). Not yet re-checked on the two CCTV photos (originals needed, the screenshots already had boxes drawn on them).

E5 with these settings (imgsz 960, conf 0.25) on the 12 test-split sample frames in `frontend/public/samples`, stall counts found vs labeled (counts only, boxes not matched to labels; full frames, while training used frames cropped to the labeled area): camera 8 (unseen) 56 vs 55, camera 3 (unseen) 27 vs 23, UFPR04 37 vs 37, UFPR05 46 vs 46, PUCPR 318 vs 195 (stalls outside the labeled area are found too), CNR cameras 1, 2, 4 to 7, 9 within 1 to 12 of the label count. CPU time 245 to 394 ms per image (earlier set). By eye on an unseen camera 3 frame: the middle row is mostly right, near-row boxes are oversized, a few far "available" boxes sit on grass edges.

### Backend: CCTV-view hint (2026-12-14)

The API now returns `view_check` (`backend/app/viewcheck.py`), a heuristic, not a classifier. A photo is flagged as "not a CCTV view" when its EXIF camera maker is a drone or phone maker, when it is portrait, or when the detection is weak (fewer than 5 stalls, or at least 75% low-confidence stalls with median confidence under 0.4). Checked with E5: none of the 12 test-split samples are flagged (median confidence 0.88 to 0.96, at most 6% low confidence); the drone photo (3 stalls, all low confidence), the deck screenshots (2 to 6 stalls) and a portrait phone photo are flagged. The 75% rule is there so that a real low-mounted CCTV photo with about 59% low-confidence stalls is not flagged; this was checked only on a screenshot, so it should be re-checked on the original photo.

### Results of E5 (measured, 2026-12-13)

Trained all 40 epochs (no early stop), about 2 h 17 min on a Colab T4, imgsz 960, batch 16. Final epoch val mAP50 0.989, mAP50-95 0.944. Weights: `outputs/best_e5_s.pt` on Drive. Evaluation by `colab_v2/eval_sets.py`, imgsz 960:

| Test set | Images | NMS mode | mAP50 | mAP50-95 | Precision | Recall | AP50 empty | AP50 occupied |
|---|---|---|---|---|---|---|---|---|
| val (held-out days + ACPDS valid) | 696 | NMS-free | 0.9889 | 0.9449 | 0.9862 | 0.9785 | 0.9884 | 0.9895 |
| val | 696 | NMS | 0.9894 | 0.9472 | 0.9907 | 0.9860 | 0.9894 | 0.9894 |
| test_days (same cameras, unseen days) | 677 | NMS-free | 0.9898 | 0.9332 | 0.9907 | 0.9921 | 0.9899 | 0.9897 |
| test_days | 677 | NMS | 0.9900 | 0.9366 | 0.9973 | 0.9973 | 0.9901 | 0.9899 |
| test_cnr_holdout (unseen cameras 3, 8) | 600 | NMS-free | 0.9811 | 0.5481 | 0.9523 | 0.9619 | 0.9770 | 0.9851 |
| test_cnr_holdout | 600 | NMS | 0.9822 | 0.5514 | 0.9570 | 0.9626 | 0.9793 | 0.9851 |
| test_acpds (unseen lots) | 27 | NMS-free | 0.8168 | 0.6014 | 0.8473 | 0.7196 | 0.7488 | 0.8847 |
| test_acpds | 27 | NMS | 0.8417 | 0.6172 | 0.8599 | 0.7504 | 0.7813 | 0.9020 |

- **Same cameras, unseen days:** about 0.99 mAP50. This only shows the model works on the training views.
- **Unseen CNR cameras (3, 8):** mAP50 0.98 but mAP50-95 only 0.55, with precision and recall both about 0.96. The model finds the stalls but the boxes do not line up at strict IoU. Hypothesis, not yet tested: loose axis-aligned labels on oblique cameras, and unlabeled cars counted as false positives.
- **Unseen lots (ACPDS test, 27 photos):** mAP50 0.82 to 0.84, recall 0.72 to 0.75. About a quarter of stalls are missed in new lots, and empty stalls (AP50 0.75 to 0.78) are harder than occupied (0.88 to 0.90). This is the honest generalization number, and it is based on only 27 photos.
- NMS is at least as good as NMS-free on mAP50 on all four sets (largest gap 0.025, on the 27-photo set, so noisy).
- Speed in validation mode on a Colab T4: about 17 to 30 ms per image, 9.95M parameters. Not a deployment benchmark.

These numbers are not comparable with phase 1 (different test sets). Not yet tested on our own photos (parking deck, drone).

### E5 failure diagnosis on top-down photos (measured, 2026-12-14)

Run locally on CPU with `best_e5_s.pt`, conf 0.25 unless noted. Photos: a 1920x1078 drone photo (roughly 400 stalls) and a parking-deck screenshot (about 45 stalls, low resolution).

| Setting | Drone boxes | Deck boxes |
|---|---|---|
| imgsz 960 (web app default) | 3 | 3 |
| imgsz 1280 | 7 | 2 |
| imgsz 1920 | 28 (boxes about twice the stall size) | 1 |
| 4x3 tiles, each run at 960 | 137 | 5 (3x2 tiles) |

Findings:
1. **Viewpoint gap (main cause).** No training image is a straight-down view. From above, an empty stall is only painted lines; the model finds stalls mainly where cars sit next to each other, and misses whole empty rows even when zoomed in. Tiling does not help the deck photo.
2. **Scale gap (second cause).** Drone stalls are much smaller in pixels than training stalls. Zooming in by tiling raises drone detections from 3 to 137 and the boxes become stall-sized.
3. Lowering the confidence threshold does not fix either problem.

Planned fixes: tiled inference for large images (no retraining); add top-down training data plus scale and 90-degree rotation augmentation in the next run.

### E5 on a CCTV photo outside the training set (visual check, 2026-12-14)

One low-mounted CCTV view, checked by eye in the web app (imgsz 960, conf 0.25, NMS): 34 stalls found, about 20 of them low confidence.
- Far rows (back lot with painted lines and the middle row of cars) are mostly missed: small, distant stalls and empty stalls.
- Near row: large, overlapping boxes and duplicates on the same stall (an empty and an occupied box can both survive, because NMS runs per class at IoU 0.7).
- A few "available" boxes sit on cars or on the camera's on-screen text.

Second CCTV view (high, rows at roughly 35 degrees to the image axes): 66 stalls found of roughly 150-200 visible. Far rows that run across the image are found well; the angled near rows get very large, overlapping boxes, several "available" boxes cover parked cars, and a whole block of rows on the right is missed. This points to box orientation (HBB on angled stalls) as a main limit, besides viewpoint variety.

Next: class-agnostic NMS and a lower NMS IoU in the backend; more CCTV viewpoints (PLds, own labeled frames); OBB, imgsz 1280 and scale augmentation in the next run (E6).

## Known limitations

- **Unlabeled cars in CNR.** In held-out camera 3 the top row of cars is unlabeled, so correct detections there count as
  false positives. Trust recall and a visual check more there.
- **Camera 9 is a night scene** with red-light artifacts. Expect it to score worst.
- **Gaps in coverage:** night/IR, fisheye, very low resolution, very high mounting, different stall markings and true
  drone top-down views. Surveillance-style views are best covered.
- ACPDS image size and EXIF orientation were not verified beforehand. The converter prints a count of non-standard orientations.

## Repo layout

```
project_notes.md           # this file
README.md                  # how to run the website
backend/                   # FastAPI app, tests
backend/models/            # committed weights: best.pt (= E6, used by the site)
frontend/                  # React + TypeScript + Vite + Tailwind (EN/ID)
frontend/public/samples/   # 12 test-split sample frames, manifest.json, README with sources and licences
colab_v2/                  # merge_datasets.py, check_labels.py, eval_sets.py,
                           # build_notebook.py, Parking_v2_training.ipynb (E5),
                           # Parking_e6_obb.ipynb (E6)
data/SOURCES.md            # per-dataset source, license, label-coverage verdict (planned)
report/                    # planned
```

## Build order

1. Done: find and verify datasets; converter, label check and notebook; smoke test.
2. Done: train and evaluate E5 and E6; the website uses E6.
3. Collect the 15 to 20 team test photos and check E6 on them (parking deck, drone).
4. Tune `CONF_THRESHOLD`, `IMGSZ` and NMS mode on validation data.
5. If CCTV or top-down views still fail: tiled inference, then PLds or own labeled photos (E8).
6. Record dataset licences in `data/SOURCES.md` (the UI wording changes are done).
7. Report.

## Rules for Claude Code

- Inspect real files before writing parsers or converters.
- Never use random image-level splits. Split by day, camera or lot.
- Check label coverage and license before using any dataset. Record the result in `data/SOURCES.md`.
- Never train on, or tune thresholds with, the team test photos or the held-out cameras and lots.
- Run a smoke test before any long training run, and ask before starting a long run.
- Keep seeds, configs and split lists under version control. Do not commit datasets or `runs/`. The website's model weights in `backend/models/` are committed (decided 2026-12-16).
- Stay within the scope above. Do not add stall types, reservation, pricing, maps, accounts, history or a database.
- Do not store or log uploaded images.
- Do not state numbers in the report that our own runs did not produce or that were not checked against a source.
- Ultralytics YOLO is AGPL-3.0: fine for coursework, flag it for any commercial use.

## Open questions / TODO

- [done] YOLO26s on merged data, RF-DETR and Oriented R-CNN dropped. Main model changed from HBB (E5) to OBB (E6) on 2026-12-14.
- [done] Camera snapshot button dropped (2026-12-16).
- [done] One weights file is kept, `backend/models/best.pt`.
- [open] Collect the 15 to 20 team test photos (still needed for the real generalization check).
- [open] Write `data/SOURCES.md` with licences and label-coverage verdicts for the datasets above.
- [open] Tune `CONF_THRESHOLD`, `IMGSZ` and NMS mode on validation data after training.
- [done] OBB comparison E6 trained and evaluated (2026-12-14).
- [open] Request PLds image credentials (UAM VPU Lab form); its stall annotations are already in MetaPKLot.
- [note] `frontend/public/samples/` redistributes 12 MetaPKLot frames, one per camera, all from the test splits (10 `test_days`, 2 `test_cnr_holdout`). The split was recomputed locally from the annotation files with the converter's functions and matches E5's test sets exactly (677 and 600 frames). Sources, licences and credits are in its README. No ACPDS images there (licence not stated).
- [open] Check the Roboflow overhead/drone sets in a browser (image count, licence, variety) if drone photos matter.
- [done] Phase-1 code and split lists removed from the repo.
- [local] Hosting for the backend and frontend stays local.
