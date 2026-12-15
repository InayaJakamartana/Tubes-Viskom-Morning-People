"""Builds dataset_explore.ipynb: inspect candidate datasets INSIDE Colab (nothing large is stored locally).

    python colab/build_dataset_explore.py

The notebook downloads ACPDS to the Colab disk, draws its labels, lists MetaPKLot's files (no images) and reads its
smallest annotation files. Only a text report and a few preview images are written to Google Drive.
"""

import json
from pathlib import Path

CELLS: list[tuple[str, str]] = []


def md(s: str) -> None:
    CELLS.append(("markdown", s.strip("\n")))


def code(s: str) -> None:
    CELLS.append(("code", s.strip("\n")))


md(r"""
# Dataset check (runs in Colab, results go to Drive)

Looks at two candidate datasets **without downloading the big one**:

* **ACPDS** (Marek, action camera, small): downloaded here, labels drawn on sample images.
* **MetaPKLot** (Hugging Face, ~5 GB): only the file list and the smallest annotation files are read.

Outputs (small) go to `PROJECT_DIR/outputs/dataset_check/`: `report.txt` and `acpds_*.jpg`.
Run all cells (Runtime → Run all). No GPU needed. When it finishes, tell Claude to read the report from Drive.
""")

code(r"""
PROJECT_DIR = "/content/drive/MyDrive/viskom_tubes"   # change if your Drive folder has another name
from google.colab import drive
drive.mount("/content/drive")

import os, json, glob, io, sys
OUT = f"{PROJECT_DIR}/outputs/dataset_check"
os.makedirs(OUT, exist_ok=True)
REPORT = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s); REPORT.append(s)
def save_report():
    open(f"{OUT}/report.txt", "w", encoding="utf-8").write("\n".join(REPORT))
    print("report saved to", f"{OUT}/report.txt")
""")

md("## 1. ACPDS: download and look at the labels")

code(r"""
URL = "https://pub-e8bbdcbe8f6243b2a9933704a9b1d8bc.r2.dev/parking%2Frois_gopro.zip"
!wget -q -O /content/acpds.zip "{URL}"
!rm -rf /content/acpds && mkdir -p /content/acpds && unzip -q -o /content/acpds.zip -d /content/acpds
log("ACPDS zip MB:", round(os.path.getsize("/content/acpds.zip") / 1e6, 1))
files = [p for p in glob.glob("/content/acpds/**/*", recursive=True) if os.path.isfile(p)]
log("files:", len(files))
for p in sorted(files)[:15]:
    log("  ", p.replace("/content/acpds/", ""))
""")

code(r"""
ann_path = next(p for p in glob.glob("/content/acpds/**/annotations.json", recursive=True))
ROOT = os.path.dirname(ann_path)
ann = json.load(open(ann_path))
log("annotations.json top-level keys:", list(ann.keys()))
for split, d in ann.items():
    if not isinstance(d, dict):
        log(split, type(d)); continue
    n_img = len(d.get("file_names", []))
    n_spaces = sum(len(r) for r in d.get("rois_list", []))
    log(f"{split}: keys={list(d.keys())} images={n_img} spaces={n_spaces}")
# one sample entry, to see the coordinate format and occupancy values
d = ann["train"]
log("sample file_name:", d["file_names"][0])
log("sample rois[0][:2]:", d["rois_list"][0][:2])
log("sample occupancy[0][:10]:", d["occupancy_list"][0][:10])
from collections import Counter
log("occupancy value counts (train):", Counter(v for o in d["occupancy_list"] for v in o))
""")

code(r"""
import cv2, numpy as np
from IPython.display import Image as IPImage, display
def draw(split, idx):
    d = ann[split]
    path = f"{ROOT}/images/{d['file_names'][idx]}"
    img = cv2.imread(path)
    if img is None:
        log("cannot read", path); return None
    h, w = img.shape[:2]
    for roi, occ in zip(d["rois_list"][idx], d["occupancy_list"][idx]):
        pts = np.array(roi, dtype=np.float32).reshape(-1, 2)
        if pts.max() <= 1.5:            # normalized coordinates
            pts = pts * [w, h]
        color = (0, 140, 255) if occ else (0, 200, 0)   # BGR: orange = value 1, green = value 0
        cv2.polylines(img, [pts.astype(np.int32)], True, color, 2)
    cv2.putText(img, f"{split} {d['file_names'][idx]}  spaces={len(d['rois_list'][idx])}", (8, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return img
saved = []
for split in ("train", "valid", "test"):
    if split not in ann: continue
    n = len(ann[split]["file_names"])
    for k, idx in enumerate(np.linspace(0, n - 1, min(3, n)).astype(int)):
        img = draw(split, int(idx))
        if img is None: continue
        img = cv2.resize(img, (1000, int(img.shape[0] * 1000 / img.shape[1])))
        p = f"{OUT}/acpds_{split}_{k}.jpg"
        cv2.imwrite(p, img); saved.append(p)
log("saved previews:", len(saved))
for p in saved[:4]:
    display(IPImage(p, width=900))
""")

md("## 2. MetaPKLot: file list only (no images downloaded)")

code(r"""
!pip install -q huggingface_hub
from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
REPO = "DSBD-Research/MetaPKLot-Dataset"
items = list(api.list_repo_tree(REPO, repo_type="dataset", recursive=True))
files = [i for i in items if hasattr(i, "size") and i.size is not None]
log("MetaPKLot files:", len(files), " total GB:", round(sum(f.size for f in files) / 1e9, 2))
from collections import defaultdict
by_dir, by_ext = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
for f in files:
    parts = f.path.split("/")
    key = "/".join(parts[:2]) if len(parts) > 2 else (parts[0] if len(parts) > 1 else "(root)")
    by_dir[key][0] += 1; by_dir[key][1] += f.size
    ext = os.path.splitext(f.path)[1].lower() or "(none)"
    by_ext[ext][0] += 1; by_ext[ext][1] += f.size
log("by extension (count, GB):")
for k, (c, s) in sorted(by_ext.items(), key=lambda kv: -kv[1][1]):
    log(f"  {k:8s} {c:7d} {s/1e9:7.2f}")
log("by folder (count, GB), top 30:")
for k, (c, s) in sorted(by_dir.items(), key=lambda kv: -kv[1][1])[:30]:
    log(f"  {k:50s} {c:7d} {s/1e9:7.2f}")
log("non-image files:")
for f in sorted(files, key=lambda f: f.size):
    if not f.path.lower().endswith((".jpg", ".jpeg", ".png")):
        log(f"  {f.size/1e6:9.2f} MB  {f.path}")
""")

code(r"""
# Read the README and the 2 smallest JSON annotation files (to learn the schema). Images are NOT downloaded.
readme = [f for f in files if f.path.lower().endswith("readme.md")]
if readme:
    p = hf_hub_download(REPO, readme[0].path, repo_type="dataset")
    log("--- README (first 6000 chars) ---"); log(open(p, encoding="utf-8").read()[:6000])
jsons = sorted([f for f in files if f.path.lower().endswith(".json")], key=lambda f: f.size)
log("JSON files:", len(jsons))
for f in jsons[:2]:
    log(f"--- {f.path} ({f.size/1e6:.1f} MB) ---")
    p = hf_hub_download(REPO, f.path, repo_type="dataset")
    j = json.load(open(p, encoding="utf-8"))
    log("top-level keys:", list(j.keys()) if isinstance(j, dict) else type(j))
    if isinstance(j, dict):
        for k, v in j.items():
            log(f"  {k}: {type(v).__name__} len={len(v) if hasattr(v, '__len__') else ''}")
        for k in ("images", "annotations", "categories"):
            if k in j and j[k]:
                log(f"  first {k}:", json.dumps(j[k][0] if isinstance(j[k], list) else j[k])[:1200])
""")

code(r"""
save_report()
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
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


if __name__ == "__main__":
    out = Path(__file__).with_name("dataset_explore.ipynb")
    out.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", out)
