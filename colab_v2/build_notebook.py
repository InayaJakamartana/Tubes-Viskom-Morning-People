#!/usr/bin/env python
"""Generates the Colab notebooks. Run: python build_notebook.py

  Parking_v2_training.ipynb  E5: YOLO26s, horizontal boxes, 960 px, 40 epochs (done 2026-12-13)
  Parking_e6_obb.ipynb       E6: YOLO26s-OBB, rotated boxes, 1280 px, 30 epochs, rotation + scale augmentation
"""

import json
import textwrap
from pathlib import Path

cells = []


def build(v: dict) -> None:
    """Writes one notebook. v holds the run settings (see E5 / E6 below)."""
    cells.clear()

    def md(s):
        cells.append({"cell_type": "markdown", "metadata": {},
                      "source": textwrap.dedent(s).strip("\n").splitlines(True)})

    def code(s):
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": textwrap.dedent(s).strip("\n").splitlines(True)})


    md(f"""
    # Parking stalls v2 ({v['title']})
    Upload these 4 files to the Colab session (left sidebar, Files, `/content`) before running:
    `merge_datasets.py`, `check_labels.py`, `eval_sets.py`, and this notebook.

    Run the cells top to bottom. Cells marked **ASK** are the long ones: do not run them until you have looked at the
    outputs above them.
    """)

    md("## 0. Settings")
    code(f"""
    PROJECT_DIR = "/content/drive/MyDrive/viskom_tubes"
    HOLDOUT_CNR = ["camera3", "camera8"]   # CNRPark-EXT cameras that are NEVER trained on (test only)
    PKLOT_PER_CAMERA = 900                 # frames per PKLot camera (thinned evenly in time)
    CNR_PER_CAMERA = 300                   # frames per CNRPark-EXT camera
    ACPDS_REPEAT = 3                       # ACPDS train photos are repeated this many times in train.txt
    MAXSIDE = 1280                         # stored image size
    IMGSZ = {v['imgsz']}                           # training / eval size
    EPOCHS = {v['epochs']}
    PATIENCE = {v['patience']}
    BATCH = {v['batch']}
    SEED = 0
    MODEL = "{v['model']}"
    RUN_NAME = "{v['run']}"
    FORMAT = "{v['fmt']}"                          # hbb = horizontal boxes, obb = rotated boxes
    DEGREES = {v['degrees']}                           # random rotation (training augmentation)
    SCALE = {v['scale']}                            # random zoom range (training augmentation)

    DATA = "{v['data']}"                 # converted dataset (local disk, fast)
    RAW = "/content/raw"                   # downloads
    """)

    md("## 1. Drive + packages")
    code("""
    from google.colab import drive
    drive.mount("/content/drive")
    import os
    os.makedirs(f"{PROJECT_DIR}/cache", exist_ok=True)
    os.makedirs(f"{PROJECT_DIR}/outputs", exist_ok=True)
    os.makedirs(f"{PROJECT_DIR}/runs", exist_ok=True)
    !pip -q install -U ultralytics huggingface_hub
    import ultralytics; print(ultralytics.__version__)
    !nvidia-smi -L
    """)

    md("""
    ## 2. Get the dataset
    If a cached zip exists on Drive it is restored (fast). Otherwise ACPDS is downloaded and the converter downloads the
    MetaPKLot frames it needs from Hugging Face (about 5 to 15 minutes).
    """)
    code("""
    import os, subprocess, zipfile, glob
    CACHE = f"{PROJECT_DIR}/cache/dataset_v2_{PKLOT_PER_CAMERA}_{CNR_PER_CAMERA}_{'-'.join(HOLDOUT_CNR)}" + ("" if FORMAT == "hbb" else f"_{FORMAT}") + ".zip"
    if os.path.exists(CACHE):
        print("restoring", CACHE)
        subprocess.run(["unzip", "-q", "-o", CACHE, "-d", "/"], check=True)
        # paths inside the list files are absolute and point at DATA, so this is enough
        print(open(f"{DATA}/stats.json").read()[:600])
    else:
        print("no cache, building")
    """)
    code("""
    if not os.path.exists(f"{DATA}/dataset.yaml"):
        os.makedirs(RAW, exist_ok=True)
        if not os.path.exists(f"{RAW}/acpds/annotations.json"):
            !wget -q -O {RAW}/acpds.zip "https://pub-e8bbdcbe8f6243b2a9933704a9b1d8bc.r2.dev/parking%2Frois_gopro.zip"
            !unzip -q -o {RAW}/acpds.zip -d {RAW}/acpds
        # the zip may contain one top-level folder
        cand = glob.glob(f"{RAW}/acpds/**/annotations.json", recursive=True)
        ACPDS_ROOT = os.path.dirname(cand[0]); print("ACPDS root:", ACPDS_ROOT)
        holdout = " ".join(HOLDOUT_CNR)
        !python merge_datasets.py --out {DATA} --meta-root {RAW}/metapklot --download --acpds-root {ACPDS_ROOT} \\
            --seed {SEED} --pklot-per-camera {PKLOT_PER_CAMERA} --cnr-per-camera {CNR_PER_CAMERA} \\
            --holdout-cnr {holdout} --acpds-repeat {ACPDS_REPEAT} --maxside {MAXSIDE} --workers 8 --format {FORMAT}
    """)
    md("""
    Read the summary above. Check: every split has images, `skipped` and `fetch problems` are small, and the test sets
    (`test_cnr_holdout`, `test_acpds`) are not empty.
    """)

    md("## 3. Look at the labels (do this before training)")
    code("""
    !python check_labels.py --data {DATA} --out {PROJECT_DIR}/outputs/label_check_{RUN_NAME}
    from IPython.display import Image, display
    display(Image(f"{PROJECT_DIR}/outputs/label_check_{RUN_NAME}/_montage.jpg"))
    """)
    md("Green = empty, orange = occupied. The boxes must sit on stalls for every source (PKLot cameras, CNR cameras, ACPDS).")

    md("## 4. Cache the converted dataset on Drive (skip if it already exists)")
    code("""
    if not os.path.exists(CACHE):
        !cd / && zip -q -r {CACHE} {DATA.lstrip('/')}
        print("saved", CACHE, os.path.getsize(CACHE) // 2**20, "MB")
    import shutil
    shutil.copy(f"{DATA}/stats.json", f"{PROJECT_DIR}/outputs/dataset_{RUN_NAME}_stats.json")
    shutil.copy(f"{DATA}/manifest.csv", f"{PROJECT_DIR}/outputs/dataset_{RUN_NAME}_manifest.csv")
    """)

    md("## 5. Smoke test (about 2 minutes). Must finish without errors")
    code("""
    from ultralytics import YOLO
    m = YOLO(MODEL)
    m.train(data=f"{DATA}/dataset.yaml", epochs=1, imgsz=640, batch=BATCH, fraction=0.02, workers=2,
            project="/content/smoke", name="s", exist_ok=True, plots=False, seed=SEED, verbose=False)
    print("smoke test OK")
    """)

    md(f"""
    ## 6. ASK: train {v['model']} (long, about {v['hours']})
    Do not run this until the smoke test passed and the label montage looked right. Checkpoints go to Drive each epoch.
    """)
    code("""
    from ultralytics import YOLO
    model = YOLO(MODEL)
    model.train(data=f"{DATA}/dataset.yaml", epochs=EPOCHS, patience=PATIENCE, imgsz=IMGSZ, batch=BATCH,
                workers=2, cache=False, seed=SEED, deterministic=True, close_mosaic=5, cos_lr=True,
                degrees=DEGREES, scale=SCALE,
                project=f"{PROJECT_DIR}/runs", name=RUN_NAME, exist_ok=True, plots=True, amp=True)
    """)
    md("**If Colab disconnected:** re-run sections 0, 1, 2 (restores from cache), then run this cell instead of the one above.")
    code("""
    from ultralytics import YOLO
    YOLO(f"{PROJECT_DIR}/runs/{RUN_NAME}/weights/last.pt").train(resume=True)
    """)

    md("## 7. Evaluate on every test set (NMS-free and NMS)")
    code("""
    !python eval_sets.py --weights {PROJECT_DIR}/runs/{RUN_NAME}/weights/best.pt --data {DATA} \\
        --imgsz {IMGSZ} --name {RUN_NAME} --out {PROJECT_DIR}/outputs/eval_v2
    import pandas as pd
    pd.read_csv(f"{PROJECT_DIR}/outputs/eval_v2/{RUN_NAME}_summary.csv")
    """)

    md("## 8. Weights for the website")
    code("""
    import shutil
    shutil.copy(f"{PROJECT_DIR}/runs/{RUN_NAME}/weights/best.pt", f"{PROJECT_DIR}/outputs/best_{RUN_NAME}.pt")
    print("saved", f"{PROJECT_DIR}/outputs/best_{RUN_NAME}.pt")
    """)


    nb = {"cells": list(cells), "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = Path(__file__).with_name(v["file"])
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", out)


E5 = dict(file="Parking_v2_training.ipynb", title="E5: YOLO26s, horizontal boxes", imgsz=960, epochs=40, patience=15,
          batch=16, model="yolo26s.pt", run="e5_s", fmt="hbb", degrees=0.0, scale=0.5, data="/content/data",
          hours="2.5 hours on a T4")
E6 = dict(file="Parking_e6_obb.ipynb", title="E6: YOLO26s-OBB, rotated boxes, 1280 px", imgsz=1280, epochs=30, patience=10,
          batch=8, model="yolo26s-obb.pt", run="e6_obb", fmt="obb", degrees=15.0, scale=0.6, data="/content/data_obb",
          hours="3 to 3.5 hours on a T4")

if __name__ == "__main__":
    for v in (E5, E6):
        build(v)
