#!/usr/bin/env python
"""Evaluate one weights file on every eval_*.yaml made by merge_datasets.py, with and without NMS.

    python eval_sets.py --weights best.pt --data /content/data --imgsz 960 --out /content/drive/.../eval_v2

Each yaml is a separate test set (val, test_days, test_cnr_holdout, test_acpds), so results are never mixed.
"""

import argparse
import csv
import json
import tempfile
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True, help="folder with eval_*.yaml and the list files")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="e5_s")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(a.weights)
    n_params = sum(p.numel() for p in model.model.parameters())
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for y in sorted(data.glob("eval_*.yaml")):
            split = y.stem.removeprefix("eval_")
            n_img = len([l for l in (data / f"{split}.txt").read_text().split("\n") if l.strip()])
            for nms_free in (True, False):
                m = model.val(data=str(y), split="val", imgsz=a.imgsz, batch=a.batch, plots=False, verbose=False,
                              project=td, name="val", exist_ok=True, nms=False if nms_free else None)
                b = m.box
                ap50 = {int(c): float(v) for c, v in zip(b.ap_class_index, b.ap50)}
                row = dict(model=a.name, test_set=split, images=n_img, nms="nms_free" if nms_free else "nms",
                           mAP50=round(float(b.map50), 4), mAP50_95=round(float(b.map), 4),
                           precision=round(float(b.mp), 4), recall=round(float(b.mr), 4),
                           AP50_empty=round(ap50.get(0, float("nan")), 4), AP50_occupied=round(ap50.get(1, float("nan")), 4),
                           ms_per_img=round(sum(m.speed.values()), 1), params=n_params, imgsz=a.imgsz)
                rows.append(row)
                print(row)
    with open(out / f"{a.name}_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / f"{a.name}_summary.json").write_text(json.dumps(rows, indent=1))
    print("wrote", out / f"{a.name}_summary.csv")


if __name__ == "__main__":
    main()
