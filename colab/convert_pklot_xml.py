"""Convert the original PKLot XML annotations to Ultralytics OBB and HBB datasets.

For every image listed in the split files:
  contour points -> cv2.minAreaRect -> cv2.boxPoints -> 4 clean corners
  (empty contour: the XML's rotatedRect is used instead; "unknown" spaces are dropped)

  OBB label line:  class x1 y1 x2 y2 x3 y3 x4 y4        (normalized 0-1)
  HBB label line:  class x_center y_center width height (axis-aligned envelope of the same corners)

Both datasets contain exactly the same objects, so E1 (HBB) and E2 (OBB) are comparable.
Classes: 0 = empty_spot, 1 = occupied_spot (PKLot occupied="0"/"1").

Output layout (Ultralytics):
  <out>/pklot_obb/images/{train,val,test}/*.jpg   <out>/pklot_obb/labels/{train,val,test}/*.txt
  <out>/pklot_hbb/images/...                      <out>/pklot_hbb/labels/...
  <out>/pklot_obb/dataset.yaml, <out>/pklot_hbb/dataset.yaml (absolute paths)
  <out>/manifest.csv   new file name -> source path, camera, weather, day, split

Usage
  python convert_pklot_xml.py --root /content/PKLot/PKLot --splits splits/main --out /content/data
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image

from pklot_common import CLASS_NAMES, parse_spaces

SPLITS = ("train", "val", "test")


def place(src: Path, dst: Path, mode: str) -> None:
    if dst.exists():
        return
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    if mode == "symlink":
        dst.symlink_to(src.resolve())
        return
    shutil.copy2(src, dst)


def clip01(v: float) -> float:
    return min(1.0, max(0.0, v))


def write_yaml(ds_dir: Path) -> None:
    names = "\n".join(f"  {k}: {v}" for k, v in CLASS_NAMES.items())
    (ds_dir / "dataset.yaml").write_text(
        f"path: {ds_dir.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n",
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path, help="PKLot root containing PUCPR/, UFPR04/, UFPR05/")
    ap.add_argument("--splits", required=True, type=Path, help="folder with train.txt, val.txt, test.txt")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--image-mode", choices=("copy", "hardlink", "symlink"), default="hardlink",
                    help="how images are placed (hardlink falls back to copy)")
    args = ap.parse_args()

    obb, hbb = args.out / "pklot_obb", args.out / "pklot_hbb"
    totals: Counter = Counter()
    rows = []
    for split in SPLITS:
        list_file = args.splits / f"{split}.txt"
        if not list_file.exists():
            continue
        rels = [ln.strip() for ln in list_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for ds in (obb, hbb):
            (ds / "images" / split).mkdir(parents=True, exist_ok=True)
            (ds / "labels" / split).mkdir(parents=True, exist_ok=True)

        for rel in rels:
            camera, weather, _, fname = rel.split("/")
            stem = fname[:-4]
            name = f"{camera}_{stem}"
            src = args.root / rel
            with Image.open(src) as im:
                W, H = im.size
            spaces, stats = parse_spaces(src.with_suffix(".xml"))
            totals.update({f"skipped_{k}": v for k, v in stats.items()})

            obb_lines, hbb_lines = [], []
            for sp in spaces:
                xs, ys = sp.corners[:, 0] / W, sp.corners[:, 1] / H
                coords = " ".join(f"{clip01(x):.6f} {clip01(y):.6f}" for x, y in zip(xs, ys))
                obb_lines.append(f"{sp.occupied} {coords}")
                x0, x1 = clip01(xs.min()), clip01(xs.max())
                y0, y1 = clip01(ys.min()), clip01(ys.max())
                hbb_lines.append(f"{sp.occupied} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}")
                totals[f"{split}_{CLASS_NAMES[sp.occupied]}"] += 1

            for ds, lines in ((obb, obb_lines), (hbb, hbb_lines)):
                place(src, ds / "images" / split / f"{name}.jpg", args.image_mode)
                (ds / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            totals[f"{split}_images"] += 1
            if not spaces:
                totals[f"{split}_images_without_labels"] += 1
            rows.append({"file": f"{name}.jpg", "source": rel, "camera": camera, "weather": weather,
                         "day": stem[:10], "split": split, "width": W, "height": H, "spaces": len(spaces)})

    if not rows:
        raise SystemExit(f"No split lists found in {args.splits}")

    for ds in (obb, hbb):
        write_yaml(ds)
    with open(args.out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    for k in sorted(totals):
        print(f"{k:40s} {totals[k]}")
    print(f"OBB dataset: {obb}\nHBB dataset: {hbb}")


if __name__ == "__main__":
    main()
