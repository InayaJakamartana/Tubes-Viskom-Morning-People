"""Draw converted labels on images for a visual check (do this before training).

Works for both OBB (9 values per line) and HBB (5 values per line) label files.
Green = empty_spot (available), amber = occupied_spot. Saves one image per sample
plus a montage grid.

Usage
  python draw_labels.py --dataset /content/data/pklot_obb --split train --n 12 --out /content/label_check
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

COLORS = {0: (60, 180, 75), 1: (0, 165, 245)}  # BGR: green, amber


def draw(img_path: Path, label_path: Path) -> np.ndarray:
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            v = line.split()
            if not v:
                continue
            cls = int(v[0])
            nums = list(map(float, v[1:]))
            if len(nums) == 8:
                pts = np.array(nums, dtype=np.float64).reshape(4, 2) * [w, h]
            elif len(nums) == 4:
                cx, cy, bw, bh = nums
                pts = np.array([[cx - bw / 2, cy - bh / 2], [cx + bw / 2, cy - bh / 2],
                                [cx + bw / 2, cy + bh / 2], [cx - bw / 2, cy + bh / 2]]) * [w, h]
            else:
                continue
            pts = pts.round().astype(np.int32)
            cv2.polylines(img, [pts], True, COLORS.get(cls, (255, 255, 255)), 2, cv2.LINE_AA)
            cv2.circle(img, tuple(pts[0]), 3, (255, 255, 255), -1)  # first corner, to check ordering
    cv2.putText(img, img_path.name[:40], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, type=Path)
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    imgs = sorted((args.dataset / "images" / args.split).glob("*.jpg"))
    if not imgs:
        raise SystemExit("no images found")
    # one sample per camera first, then random
    rng = random.Random(args.seed)
    by_cam: dict[str, list[Path]] = {}
    for p in imgs:
        by_cam.setdefault(p.name.split("_")[0], []).append(p)
    picks = [rng.choice(v) for v in by_cam.values()]
    rest = [p for p in imgs if p not in picks]
    picks += rng.sample(rest, min(len(rest), max(0, args.n - len(picks))))

    args.out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for p in picks:
        lab = args.dataset / "labels" / args.split / (p.stem + ".txt")
        im = draw(p, lab)
        cv2.imwrite(str(args.out / p.name), im)
        tiles.append(cv2.resize(im, (640, 360)))
    cols = 3
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(str(args.out / "_montage.jpg"), grid)
    print(f"{len(picks)} images drawn to {args.out} (montage: _montage.jpg)")


if __name__ == "__main__":
    main()
