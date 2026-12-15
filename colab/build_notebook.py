"""Builds PKLot_training.ipynb from the cell list below (keeps the notebook diff-friendly).

    python colab/build_notebook.py
"""

import json
from pathlib import Path

CELLS: list[tuple[str, str]] = []


def md(s: str) -> None:
    CELLS.append(("markdown", s.strip("\n")))


def code(s: str) -> None:
    CELLS.append(("code", s.strip("\n")))


md(r"""
# PKLot: OBB vs HBB training (YOLO26m-OBB vs YOLO26m)

Tugas Besar Visi Komputer. Runs the data pipeline and experiments **E1 (HBB control)** and **E2 (OBB target model)**.

**Before you start:** `Runtime → Change runtime type → GPU` (T4 or better).

Run the cells top to bottom. Everything that must survive a disconnect (split lists, training runs, metrics,
weights) is written to Google Drive under `PROJECT_DIR`. The 4.9 GB PKLot download and the converted
images live on the Colab disk (`/content`), which is wiped when the session ends; step 3b can cache the
converted dataset on Drive so later sessions skip the download.

| Step | What it does |
|---|---|
| 1 | settings, Drive, GPU check, install Ultralytics |
| 2 | download + extract the original PKLot (XML with rotated rectangles) |
| 3 | day-based splits, XML → OBB/HBB labels, **visual label check** |
| 4 | smoke test (tiny subset, 1 epoch) |
| 5 | E2: YOLO26m-OBB full training |
| 6 | E1: YOLO26m HBB full training |
| 7 | evaluation on the test split (with and without NMS, per camera) |
| 8 | copy `best.pt` for the website |
""")

md("## 1. Settings, Drive, GPU")

code(r"""
# ---- settings (change here) ------------------------------------------------
PROJECT_DIR = "/content/drive/MyDrive/viskom_tubs"   # the folder you uploaded `colab/` into
IMGSZ   = 1280      # 640 for the ablation / if memory is short
EPOCHS  = 100
BATCH   = 8         # lower to 4 if you get "CUDA out of memory"; keep E1 and E2 equal
SEED    = 0
BUDGET  = 5000      # total images across train/val/test (subsampled by camera and day)
WORKERS = 2         # Colab has 2 CPU cores
CACHE   = False     # "disk" speeds up epochs but needs ~15 GB of Colab disk
EXCLUDE_CAMERAS = []          # e.g. ["PUCPR"]: PUCPR labels only ~100 of ~300 visible stalls
HOLDOUT_CAMERA  = "UFPR05"    # for the generalization split (whole camera held out)
# ---------------------------------------------------------------------------
""")

code(r"""
from google.colab import drive
drive.mount("/content/drive")

import os, sys, subprocess, json
CODE_DIR = f"{PROJECT_DIR}/colab"
OUT_DIR  = f"{PROJECT_DIR}/outputs"
RUNS_DIR = f"{PROJECT_DIR}/runs"
DATA_DIR = "/content/data"
RAW_DIR  = "/content/raw"
for d in (OUT_DIR, RUNS_DIR, DATA_DIR, RAW_DIR):
    os.makedirs(d, exist_ok=True)
assert os.path.exists(f"{CODE_DIR}/make_splits.py"), f"Upload the colab/ folder to {CODE_DIR} first"
sys.path.insert(0, CODE_DIR)
os.chdir(CODE_DIR)
!nvidia-smi --query-gpu=name,memory.total --format=csv
""")

code(r"""
!pip install -q -U ultralytics
import ultralytics, torch
print("ultralytics", ultralytics.__version__, "| torch", torch.__version__, "| cuda", torch.cuda.is_available())
assert torch.cuda.is_available(), "No GPU: Runtime → Change runtime type → GPU"
""")

md(r"""
## 2. Download the original PKLot (UFPR, CC BY 4.0)

~4.9 GB, a few minutes on Colab. Only `PKLot/PKLot` (full frames + XML) is extracted; the
`PKLotSegmented` crops are skipped. **Skip this step** if step 3b already cached the converted dataset on
Drive (the next cell checks).
""")

code(r"""
CACHE_ZIP = f"{PROJECT_DIR}/cache/pklot_converted.zip"
HAVE_CACHE = os.path.exists(CACHE_ZIP)
print("cached converted dataset on Drive:", HAVE_CACHE)
if HAVE_CACHE:
    !unzip -q -o "{CACHE_ZIP}" -d /content
    print("restored", DATA_DIR, "→ skip to step 4")
""")

code(r"""
PKLOT_ROOT = f"{RAW_DIR}/PKLot/PKLot"
if not HAVE_CACHE and not os.path.isdir(PKLOT_ROOT):
    !wget -q --show-progress -O /content/PKLot.tar.gz https://www.inf.ufpr.br/vri/databases/PKLot.tar.gz
    !tar -xzf /content/PKLot.tar.gz -C {RAW_DIR} --wildcards "PKLot/PKLot/*"
    !rm -f /content/PKLot.tar.gz
if os.path.isdir(PKLOT_ROOT):
    !ls {PKLOT_ROOT}
    for cam in sorted(os.listdir(PKLOT_ROOT)):
        n_xml = int(subprocess.check_output(f"find {PKLOT_ROOT}/{cam} -name '*.xml' | wc -l", shell=True))
        n_jpg = int(subprocess.check_output(f"find {PKLOT_ROOT}/{cam} -name '*.jpg' | wc -l", shell=True))
        print(f"{cam:8s} xml={n_xml:6d} jpg={n_jpg:6d}")
""")

code(r"""
# Inspect one real XML before trusting the converter (project rule).
if os.path.isdir(PKLOT_ROOT):
    sample = subprocess.check_output(f"find {PKLOT_ROOT}/UFPR04 -name '*.xml' | head -1", shell=True).decode().strip()
    print(sample); print(open(sample).read()[:900])
""")

md(r"""
## 3. Splits by day → convert XML → check labels

* `make_splits.py`: every frame of one day goes to one split; equal budget per camera; fixed seed.
  The split lists are written to Drive (`outputs/splits/`). **Download them and commit them to `data/splits/` in the repo.**
* `convert_pklot_xml.py`: contour → `cv2.minAreaRect` → 4 corners → OBB labels; HBB labels from the same corners.
""")

code(r"""
if not HAVE_CACHE:
    ex = ("--exclude-cameras " + " ".join(EXCLUDE_CAMERAS)) if EXCLUDE_CAMERAS else ""
    !python make_splits.py --root {PKLOT_ROOT} --out {OUT_DIR}/splits/main --budget {BUDGET} --seed {SEED} {ex}
    !python make_splits.py --root {PKLOT_ROOT} --out {OUT_DIR}/splits/holdout_{HOLDOUT_CAMERA} --budget {BUDGET} --seed {SEED} --holdout-camera {HOLDOUT_CAMERA} {ex}
""")

code(r"""
if not HAVE_CACHE:
    !python convert_pklot_xml.py --root {PKLOT_ROOT} --splits {OUT_DIR}/splits/main --out {DATA_DIR}
    !cp {DATA_DIR}/manifest.csv {OUT_DIR}/splits/main/manifest.csv
OBB_YAML = f"{DATA_DIR}/pklot_obb/dataset.yaml"
HBB_YAML = f"{DATA_DIR}/pklot_hbb/dataset.yaml"
print(open(OBB_YAML).read())
""")

md(r"""
### 3a. Visual label check: **look at these before training**

Green = empty, amber = occupied, white dot = first corner. Boxes must sit on the stalls in every camera.
If anything is off, stop and fix the converter.
""")

code(r"""
from IPython.display import Image as IPImage, display
!python draw_labels.py --dataset {DATA_DIR}/pklot_obb --split train --n 9 --out {OUT_DIR}/label_check/obb
!python draw_labels.py --dataset {DATA_DIR}/pklot_hbb --split train --n 3 --out {OUT_DIR}/label_check/hbb
display(IPImage(f"{OUT_DIR}/label_check/obb/_montage.jpg", width=1100))
display(IPImage(f"{OUT_DIR}/label_check/hbb/_montage.jpg", width=1100))
""")

md("### 3b. (optional) Cache the converted dataset on Drive (~1-2 GB) so the next session skips steps 2-3")

code(r"""
if not HAVE_CACHE:
    os.makedirs(f"{PROJECT_DIR}/cache", exist_ok=True)
    !cd /content && zip -q -r -0 /content/pklot_converted.zip data && cp /content/pklot_converted.zip "{CACHE_ZIP}" && rm /content/pklot_converted.zip
    print("cached to", CACHE_ZIP)
""")

md(r"""
## 4. Smoke test (required before any long run)

2% of the training images, 1 epoch, both models. This only checks that labels load and training runs;
the metrics mean nothing.
""")

code(r"""
from ultralytics import YOLO
for weights, data in (("yolo26m-obb.pt", OBB_YAML), ("yolo26m.pt", HBB_YAML)):
    m = YOLO(weights)
    m.train(data=data, imgsz=640, epochs=1, batch=4, fraction=0.02, workers=WORKERS, seed=SEED,
            project="/content/smoke", name=weights.split(".")[0], exist_ok=True, plots=False, val=True)
print("smoke test OK")
""")

md(r"""
## 5. E2: YOLO26m-OBB (target model, deployed in the website)

Runs are saved to Drive (`runs/e2_obb`). If Colab disconnects, re-run step 1, then the **resume** cell.
""")

code(r"""
from ultralytics import YOLO
model = YOLO("yolo26m-obb.pt")
model.train(data=OBB_YAML, imgsz=IMGSZ, epochs=EPOCHS, batch=BATCH, seed=SEED, workers=WORKERS, cache=CACHE,
            project=RUNS_DIR, name="e2_obb", exist_ok=True)
""")

code(r"""
# RESUME E2 after a disconnect (only run this if training stopped early)
from ultralytics import YOLO
YOLO(f"{RUNS_DIR}/e2_obb/weights/last.pt").train(resume=True)
""")

md("## 6. E1: YOLO26m HBB (control): same data, split, seed and hyperparameters")

code(r"""
from ultralytics import YOLO
model = YOLO("yolo26m.pt")
model.train(data=HBB_YAML, imgsz=IMGSZ, epochs=EPOCHS, batch=BATCH, seed=SEED, workers=WORKERS, cache=CACHE,
            project=RUNS_DIR, name="e1_hbb", exist_ok=True)
""")

code(r"""
# RESUME E1 after a disconnect
from ultralytics import YOLO
YOLO(f"{RUNS_DIR}/e1_hbb/weights/last.pt").train(resume=True)
""")

md(r"""
## 7. Evaluate on the held-out test split

mAP@0.5, mAP@0.5:0.95, AP75, per-class AP, per camera, latency, parameters, each **with and without NMS**.
Results go to `outputs/eval/*.json` and `outputs/eval/summary.csv`.
""")

code(r"""
!python evaluate.py --weights {RUNS_DIR}/e2_obb/weights/best.pt --data {OBB_YAML} --imgsz {IMGSZ} --name e2_obb --out {OUT_DIR}/eval
!python evaluate.py --weights {RUNS_DIR}/e1_hbb/weights/best.pt --data {HBB_YAML} --imgsz {IMGSZ} --name e1_hbb --out {OUT_DIR}/eval
import pandas as pd
pd.read_csv(f"{OUT_DIR}/eval/summary.csv")
""")

md(r"""
## 8. Weights for the website

Download `outputs/best_e2_obb.pt` from Drive and save it in the repo as `backend/models/best.pt`.
Use the step-7 table (validation split for tuning, test split for reporting) to pick `CONF_THRESHOLD`
and `USE_NMS_FREE` for the backend.
""")

code(r"""
import shutil
shutil.copy(f"{RUNS_DIR}/e2_obb/weights/best.pt", f"{OUT_DIR}/best_e2_obb.pt")
shutil.copy(f"{RUNS_DIR}/e1_hbb/weights/best.pt", f"{OUT_DIR}/best_e1_hbb.pt")
print("saved to", OUT_DIR)
""")

md(r"""
## (optional) Ablation: imgsz 640

Set `IMGSZ = 640` in step 1, and change `name=` to `e2_obb_640` / `e1_hbb_640` in steps 5-6 so the 1280 runs are not overwritten.
""")


def build() -> dict:
    cells = []
    for kind, src in CELLS:
        lines = src.splitlines(keepends=True)
        cell = {"cell_type": kind, "metadata": {}, "source": lines}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


if __name__ == "__main__":
    out = Path(__file__).with_name("PKLot_training.ipynb")
    out.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", out)
