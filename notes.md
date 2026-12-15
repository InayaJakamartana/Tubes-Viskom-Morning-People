# Project notes: parking stall detection

Status: phase 2 model E5 trained and evaluated; testing on own photos is next. Numbers marked "measured" come from our own runs. Anything marked "pending" has not been run yet.

## 1. Goal

1. Detect parking stalls (empty and occupied) in any parking lot photo.
2. Train fast, using lightweight models.

The web app takes a photo and returns stalls with an empty/occupied label, as 4-corner polygons.

## 2. Phase 1: PKLot-only pipeline (discarded)

### Pipeline
- Data: original PKLot XML annotations, about 5,000 frames, split by day and camera (never randomly by image).
- Converted to oriented boxes (OBB) and horizontal boxes (HBB) with our own converter (`colab/`).
- Models: YOLO26m-OBB (E2) and YOLO26m HBB (E1), imgsz 1280, 100 epochs, Colab T4.
- Backend: FastAPI, supports both OBB and HBB weights. Frontend: React + TypeScript + Vite + Tailwind.

### Results (measured, PKLot test set, all cameras)

| Model | NMS mode | mAP50 | mAP50-95 | ms/img |
|---|---|---|---|---|
| E2 OBB | NMS-free | 0.9894 | 0.9429 | 55 |
| E2 OBB | NMS | 0.9893 | 0.9461 | 67 |
| E1 HBB | NMS-free | 0.9895 | 0.9579 | 64 |
| E1 HBB | NMS | 0.9896 | 0.9609 | 63 |

OBB and HBB mAP use different IoU definitions, so these two rows are not a fair comparison of accuracy. Weakest camera for OBB: UFPR04 (mAP50-95 0.79).

### Why it was dropped
The numbers look excellent but the model does not work outside PKLot. Tested on real photos:

- Parking-deck photo: found 1 stall at 40% confidence, about 30 were visible.
- Top-down drone photo (1920x1080): 0 boxes at confidence 0.25, 0.10, 0.03 and 0.01. At imgsz 1920 and confidence 0.01, only 10 boxes, mostly wrong.
- PKLot photo from the app: only 75 stalls found, with many empty stalls missed.

Causes found:
1. **Three fixed cameras.** The model learned those three views, not "parking stalls". Lowering the confidence threshold does not help. Model size is not the bottleneck; data diversity is.
2. **Partial labels.** PKLot labels only a fixed subset of stalls per camera. In 9 sampled training frames the ground truth had 100 boxes (PUCPR), 28 (UFPR04) and 40 (UFPR05). The model learned to ignore every unlabeled stall. mAP does not show this because the test set has the same gaps.
3. **Roboflow export.** The local `Data/` folder is a stretched 640x640 axis-aligned export with leaky splits, so it was not used for training.

## 3. Phase 2: merged multi-dataset pipeline (current)

### What changed
| | Phase 1 | Phase 2 |
|---|---|---|
| Data | PKLot only, 3 cameras | PKLot + CNRPark-EXT (9 cameras) + ACPDS |
| Labels | partial stalls per frame | PKLot cropped to its fully labeled region |
| Model | YOLO26m, OBB and HBB | YOLO26s, HBB |
| imgsz | 1280 | 960 (images stored at max side 1280) |
| Epochs | 100 | 40 (patience 15) |
| Evaluation | one PKLot test set | separate test sets for unseen days, unseen cameras, unseen lots |

### Datasets
- **MetaPKLot** (Hugging Face `DSBD-Research/MetaPKLot-Dataset`): PKLot and CNRPark-EXT with COCO annotations. Licenses: PKLot CC BY 4.0, CNRPark-EXT ODbL v1.0.
  - Each frame has an `annotationsRectangle`, the region where every stall is labeled. We crop each frame to it. PUCPR then has 195 labeled stalls per frame instead of 100.
  - CNR cameras label only a fixed set of stalls (for example 10 on camera 2). Cars elsewhere in the frame are unlabeled.
- **ACPDS** (Marek, action camera on a pole): 231 train / 35 valid / 27 test photos, 4-point stall quads, varied oblique and near-top-down views. Code is MIT; the data license is not stated, so it is used for coursework only and not redistributed.
- Rejected after checking: CARPK (cars only, no empty stalls), APKLOT and ParkSeg12k (segment parking areas, not stalls).
- Not available: a verified true drone top-down stall dataset. This is still a gap.

### Splits (nothing is split randomly by image)
- MetaPKLot cameras: frames thinned evenly in time (PKLot 900 per camera, CNR 300 per camera), then whole days go to train, val or test_days (about 70/15/15, seed 0).
- CNRPark-EXT cameras 3 and 8: never trained on, used only as `test_cnr_holdout`.
- ACPDS: train goes to train (each image repeated 3 times), valid to val, test to `test_acpds` (27 photos, unseen lots).

Converted dataset (measured from `stats.json`):

| Split | Images | Boxes |
|---|---|---|
| train | 3,693 (4,155 list lines) | 239,430 |
| val | 696 | 54,477 |
| test_days | 677 | 51,415 |
| test_cnr_holdout | 600 | 23,400 |
| test_acpds | 27 | 1,490 |

Empty and occupied are balanced in train (119,104 and 120,326 boxes). All labels were checked visually on a montage before training.

### Training
YOLO26s HBB from the COCO-pretrained `yolo26s.pt`, batch 16, close_mosaic 5, cosine LR, seed 0. Checkpoints are saved to Google Drive every epoch. Evaluation runs on each test set separately, with and without NMS (`eval_sets.py`).

Results (measured, 2026-12-13): trained all 40 epochs in about 2 h 17 min on a T4. Evaluation at imgsz 960:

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


## 4. Reasons behind the decisions

### Why restart instead of patching phase 1
Phase 1 scored about 0.99 mAP50 and still failed on real photos. The problem was the data, so a bigger model or a lower threshold would not fix it. Fixing the data meant new datasets, a new converter and new splits, which is a restart.

### Why YOLO26s
Lightweight, fast to train and run, and COCO-pretrained so it already knows cars and scenes. Phase 1 showed model size was not the limit. YOLO26n is the fallback if a lighter model is needed.

### Why HBB only
- The priority was generalization and speed. The bottleneck was data diversity, not box type.
- HBB lets one simple converter merge all three datasets.
- In phase 1 OBB and HBB both reached about 0.989 mAP50. The mAP50-95 values use different IoU definitions, so there was no evidence OBB is better.
- The API still returns 4-corner polygons, so the UI does not depend on the box type.
- Known cost: on oblique cameras (CNR 1, 2, 4, 5) horizontal boxes around slanted stalls are loose and overlap, which can lower strict-IoU scores.
- OBB is a planned experiment, not ruled out. The data supports it (ACPDS quads, MetaPKLot rotated rectangles). It would use the same splits for a like-for-like comparison.

### Why crop PKLot to the labeled region
Unlabeled stalls inside the image are taught as background, which caused the missed empty stalls. Cropping to `annotationsRectangle` removes the unlabeled area.

### Why hold out whole cameras and lots
Splitting by day on the same camera only shows the model works on the same view. Held-out cameras (CNR 3, 8) and held-out lots (ACPDS test) measure generalization, which is the actual goal.

### Why datasets are processed in Colab
Local storage is short. Datasets are downloaded and converted in Colab, and only small outputs are saved to Drive.

## 5. Known limitations

- **Unlabeled cars in CNR.** In held-out camera 3 the top row of cars is unlabeled. Correct detections there count as false positives, so its precision understates real performance. Trust recall and a visual check more there.
- **Camera 9 is a night scene** with red-light artifacts. Expect it to score worst.
- **Gaps in coverage:** night/IR, fisheye, very low resolution, very high mounting, and different stall markings. Surveillance-style views are best covered. True drone top-down views are not covered by verified data.
- ACPDS image size and EXIF orientation were not verified beforehand. The converter prints a count of non-standard orientations.
- The `removed_images` and non-working-day lists from MetaPKLot are not applied yet, because their format was not checked.

## 6. Next steps

1. Finish training and run evaluation on all test sets. Record the numbers here.
2. Test on our own photos (parking deck, drone), which is the real check.
3. If loose boxes hurt, train `yolo26s-obb` on the same splits and compare.
4. If drone or top-down views still fail, add more diverse data (own labeled photos, or pseudo-labels from a large zero-shot model).
5. UI changes: deferred. Show a message when few or low-confidence stalls are found.

## 7. Rules we keep

- Inspect real files before writing parsers.
- Split by day, camera or lot, never randomly by image.
- Smoke test first, ask before any long run.
- Keep seeds, configs and split lists under version control. Do not commit datasets, weights or `runs/`.
- No uploaded-image storage or logging.
- Report only numbers our own runs produced.
- Record dataset licenses (YOLO is AGPL-3.0, relevant if commercial use comes up).

## 8. Files

- Phase 1: `colab/` (converter, training notebook, evaluation), `backend/`, `frontend/`, `project.md`.
- Phase 2: `colab_v2/` (`merge_datasets.py`, `check_labels.py`, `eval_sets.py`, `build_notebook.py`, `Parking_v2_training.ipynb`), `project.new.md` (draft plan, not yet updated).
