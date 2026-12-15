"""Builds dataset_explore2.ipynb: look inside MetaPKLot's annotations (small files only) in Colab.

    python colab/build_dataset_explore2.py

Question it answers: does MetaPKLot label (almost) every stall in PKLot / CNRPark-EXT frames, unlike the original PKLot?
Downloads the README, five small annotation archives and three images. Writes report + previews to Drive.
"""

import json
from pathlib import Path

CELLS: list[tuple[str, str]] = []


def md(s: str) -> None:
    CELLS.append(("markdown", s.strip("\n")))


def code(s: str) -> None:
    CELLS.append(("code", s.strip("\n")))


md(r"""
# MetaPKLot annotation check (Colab → Drive)

Downloads only small files: the README, five annotation archives (PUCPR original and cropped, UFPR04, CNRPark camera 2
spots and cars) and three images. Prints how many parking spots are labeled per image and draws the labels.
Outputs go to `PROJECT_DIR/outputs/dataset_check/`. Run all cells; no GPU needed.
""")

code(r"""
PROJECT_DIR = "/content/drive/MyDrive/viskom_tubes"   # change if your Drive folder has another name
from google.colab import drive
drive.mount("/content/drive")
import os, json, glob, re, tarfile
from collections import Counter, defaultdict
OUT = f"{PROJECT_DIR}/outputs/dataset_check"
os.makedirs(OUT, exist_ok=True)
REPORT = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s); REPORT.append(s)
def save_report():
    open(f"{OUT}/report2.txt", "w", encoding="utf-8").write("\n".join(REPORT))
    print("report saved to", f"{OUT}/report2.txt")
!pip install -q huggingface_hub
from huggingface_hub import HfApi, hf_hub_download
REPO = "DSBD-Research/MetaPKLot-Dataset"
""")

md("## 1. README: what is `annotationsRectangle`?")

code(r"""
p = hf_hub_download(REPO, "README.md", repo_type="dataset")
txt = open(p, encoding="utf-8").read()
open(f"{OUT}/metapklot_README.md", "w", encoding="utf-8").write(txt)
log("README chars:", len(txt))
log("headings:"); [log("  ", l) for l in txt.splitlines() if l.startswith("#")]
m = re.search(r"annotationsRectangle", txt)
if m:
    log("--- context around the first 'annotationsRectangle' ---")
    log(txt[max(0, m.start() - 800): m.start() + 1800])
else:
    log("'annotationsRectangle' not found in README")
""")

md("## 2. Download and unpack five small annotation archives")

code(r"""
TARGETS = {
    "pucpr_original": "annotations/original/spots/PKLot/pucpr_spots.tar.xz",
    "pucpr_cropped":  "annotations/cropped/spots/PKLot/pucpr_spots.tar.xz",
    "ufpr04_original": "annotations/original/spots/PKLot/ufpr04_spots.tar.xz",
    "cnr2_original":  "annotations/original/spots/CNRPark-EXT/cnr-camera-2_spots.tar.xz",
    "cnr2_cars":      "annotations/original/cars/CNRPark-EXT/cnr-camera-2_cars.tar.xz",
}
EX = {}
for name, rel in TARGETS.items():
    p = hf_hub_download(REPO, rel, repo_type="dataset")
    d = f"/content/meta/{name}"; os.makedirs(d, exist_ok=True)
    with tarfile.open(p) as t:
        members = t.getnames()
        try:
            t.extractall(d, filter="data")
        except TypeError:
            t.extractall(d)
    EX[name] = d
    log(f"{name}: {len(members)} archive members; first: {members[:3]}")
""")

md("## 3. Schema and spots per image")

code(r"""
def load_all(name, limit=3):
    out = []
    for f in sorted(glob.glob(f"{EX[name]}/**/*.json", recursive=True))[:limit]:
        out.append((f, json.load(open(f, encoding="utf-8"))))
    return out

DATA = {}
for name in EX:
    log(f"==== {name}")
    items = load_all(name)
    DATA[name] = items
    log("json files (first 3):", [(f.replace('/content/meta/', ''), round(os.path.getsize(f) / 1e6, 2)) for f, _ in items])
    for f, j in items:
        if not isinstance(j, dict):
            log("  not a dict:", type(j)); continue
        log("  top-level keys:", list(j.keys()))
        for k, v in j.items():
            if isinstance(v, (list, dict)):
                log(f"    {k}: {type(v).__name__} len={len(v)}")
        cats = j.get("categories")
        if cats: log("  categories:", cats)
        if j.get("images"):
            log("  first image entry:", json.dumps(j["images"][0])[:900])
        if j.get("annotations"):
            log("  first annotation:", json.dumps(j["annotations"][0])[:1100])
            cnt = Counter(a.get("image_id") for a in j["annotations"])
            v = sorted(cnt.values())
            log(f"  annotated images={len(v)} of {len(j['images'])}; per-image annotations min={v[0]} median={v[len(v)//2]} max={v[-1]}")
            log("  annotations per category_id:", Counter(a.get("category_id") for a in j["annotations"]))
        break
""")

md("## 4. Draw labels on three images")

code(r"""
api = HfApi()
tree = [i for i in api.list_repo_tree(REPO, repo_type="dataset", recursive=True) if i.path.lower().endswith((".jpg", ".jpeg", ".png"))]
by_base = defaultdict(list)
for i in tree: by_base[os.path.basename(i.path)].append(i.path)
log("images in repo listing:", len(tree))

import cv2, numpy as np
from IPython.display import Image as IPImage, display

def pick_image(j):
    cnt = Counter(a["image_id"] for a in j["annotations"])
    mid = sorted(cnt.items(), key=lambda kv: kv[1])[len(cnt) // 2][0]
    return next(i for i in j["images"] if i["id"] == mid)

def poly_of(a):
    seg = a.get("segmentation")
    if isinstance(seg, list) and seg and isinstance(seg[0], list) and len(seg[0]) >= 6:
        return np.array(seg[0], dtype=np.float32).reshape(-1, 2)
    b = a.get("bbox")
    if b:
        x, y, w, h = b
        return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)
    return None

def draw(name, hint):
    f, j = DATA[name][0]
    cats = {c["id"]: c["name"] for c in j.get("categories", [])}
    im = pick_image(j)
    fn = im["file_name"]
    cand = by_base.get(os.path.basename(fn), [])
    cand = [c for c in cand if hint.lower() in c.lower()] or cand
    if not cand:
        log(f"{name}: image {fn} not found in repo listing"); return
    path = hf_hub_download(REPO, cand[0], repo_type="dataset")
    img = cv2.imread(path)
    n = 0
    for a in j["annotations"]:
        if a["image_id"] != im["id"]: continue
        pts = poly_of(a)
        if pts is None: continue
        c = cats.get(a.get("category_id"), str(a.get("category_id")))
        color = (0, 200, 0) if "empty" in c.lower() else (0, 140, 255)
        cv2.polylines(img, [pts.astype(np.int32)], True, color, 2); n += 1
    extra = {k: v for k, v in im.items() if "rect" in k.lower()}
    log(f"{name}: drew {n} annotations on {cand[0]} ({img.shape[1]}x{img.shape[0]}); rectangle-like image fields: {extra}")
    if "annotationsRectangle" in im:
        r = im["annotationsRectangle"]
        try:
            x, y, w, h = [int(v) for v in r][:4]
            cv2.rectangle(img, (x, y), (x + w, y + h), (255, 120, 0), 3)
        except Exception as e:
            log("could not draw annotationsRectangle:", r, e)
    cv2.putText(img, f"{name}: {n} spots", (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    h, w = img.shape[:2]
    img = cv2.resize(img, (1100, int(h * 1100 / w)))
    p = f"{OUT}/meta_{name}.jpg"; cv2.imwrite(p, img); display(IPImage(p, width=900))

for name, hint in (("pucpr_original", "PUCPR"), ("ufpr04_original", "UFPR04"), ("cnr2_original", "camera2")):
    try:
        draw(name, hint)
    except Exception as e:
        log(f"draw {name} failed: {type(e).__name__}: {e}")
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
    out = Path(__file__).with_name("dataset_explore2.ipynb")
    out.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", out)
