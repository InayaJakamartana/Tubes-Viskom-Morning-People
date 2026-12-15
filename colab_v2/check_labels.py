#!/usr/bin/env python
"""Draw YOLO labels on sample images (one per camera/source) and save a montage: the visual label check.

    python check_labels.py --data /content/data --out /content/drive/.../label_check_v2

Green = empty_spot, amber = occupied_spot. Boxes must sit on the stalls in EVERY source before you train.
"""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

COLORS = {0: (0, 200, 0), 1: (0, 140, 255)}  # BGR


def source_key(name: str) -> str:
    parts = name.split("_")
    return "_".join(parts[:2]) if parts[0] in ("pklot", "cnr") else parts[0]


def draw(img_path: Path, label_path: Path, width: int) -> np.ndarray:
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    n = 0
    for line in label_path.read_text().split("\n"):
        if not line.strip():
            continue
        parts = line.split()
        c = parts[0]
        if len(parts) == 9:  # rotated box: 4 corners
            pts = np.array([[float(parts[i]) * w, float(parts[i + 1]) * h] for i in range(1, 9, 2)], np.int32)
            cv2.polylines(img, [pts], True, COLORS[int(c)], max(1, w // 500))
        else:
            cx, cy, bw, bh = parts[1:5]
            x0, y0 = int((float(cx) - float(bw) / 2) * w), int((float(cy) - float(bh) / 2) * h)
            x1, y1 = int((float(cx) + float(bw) / 2) * w), int((float(cy) + float(bh) / 2) * h)
            cv2.rectangle(img, (x0, y0), (x1, y1), COLORS[int(c)], max(1, w // 500))
        n += 1
    s = width / w
    img = cv2.resize(img, (width, max(1, int(h * s))))
    cv2.putText(img, f"{img_path.stem[:34]}  boxes={n}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lists", nargs="*", default=["train", "test_cnr_holdout", "test_acpds"])
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--width", type=int, default=520)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    by_key: dict[str, list[Path]] = {}
    for lst in a.lists:
        f = data / f"{lst}.txt"
        if not f.exists():
            continue
        for line in f.read_text().split("\n"):
            if line.strip():
                p = Path(line.strip())
                by_key.setdefault(source_key(p.stem), []).append(p)
    rng = random.Random(a.seed)
    tiles = []
    for key in sorted(by_key):
        p = rng.choice(sorted(set(by_key[key])))
        lbl = p.parent.parent.parent / "labels" / "all" / (p.stem + ".txt")
        tiles.append(draw(p, lbl, a.width))
        print(f"{key:18s} {p.name}")
    if not tiles:
        raise SystemExit("no images found")
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % a.cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)]
    cv2.imwrite(str(out / "_montage.jpg"), np.vstack(rows))
    print("wrote", out / "_montage.jpg")


if __name__ == "__main__":
    main()
