"""Evaluate a trained YOLO26 model (OBB or HBB) on a split, with and without NMS, overall and per camera.

Metrics: mAP@0.5, mAP@0.5:0.95, AP75, per-class AP@0.5 and AP@0.5:0.95, latency (ms/img), parameters.
Writes <out>/<name>.json and appends rows to <out>/summary.csv.

Per-camera numbers use list files (test_<CAMERA>.txt) next to the dataset; camera = file-name prefix
written by convert_pklot_xml.py (e.g. UFPR04_2012-12-07_10_00_00.jpg).

Usage
  python evaluate.py --weights runs/e2_obb/weights/best.pt --data /content/data/pklot_obb/dataset.yaml --imgsz 1280 --name e2_obb --out outputs/eval
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import yaml
from ultralytics import YOLO

CLASS_NAMES = {0: "empty_spot", 1: "occupied_spot"}


def nms_kwargs(nms_free: bool) -> dict:
    """Checked in Ultralytics 8.4.231 (engine/validator.py, nn/backends/pytorch.py):
    `nms=False` selects the YOLO26 one-to-one head (NMS-free); `nms=None` (the default) selects the
    one-to-many head followed by classic NMS. (`end2end=` is a deprecated alias.)"""
    return {"nms": False if nms_free else None}


def camera_yamls(data_yaml: Path, split: str, tmp: Path) -> dict[str, Path]:
    cfg = yaml.safe_load(data_yaml.read_text())
    root = Path(cfg["path"])
    img_dir = root / cfg[split]
    by_cam: dict[str, list[str]] = {}
    for p in sorted(img_dir.glob("*.jpg")):
        by_cam.setdefault(p.name.split("_")[0], []).append(str(p.resolve()))
    out = {}
    for cam, files in by_cam.items():
        lst = root / f"{split}_{cam}.txt"
        lst.write_text("\n".join(files) + "\n")
        c = dict(cfg, **{split: str(lst)})
        y = tmp / f"{cam}.yaml"
        y.write_text(yaml.safe_dump(c))
        out[cam] = y
    return out


def run_val(model: YOLO, data: Path, split: str, imgsz: int, batch: int, nms_free: bool, project: Path) -> dict:
    m = model.val(data=str(data), split=split, imgsz=imgsz, batch=batch, plots=False, verbose=False,
                project=str(project), name="val", exist_ok=True, **nms_kwargs(nms_free))
    b = m.box
    per_class = {}
    for i, c in enumerate(b.ap_class_index):
        per_class[CLASS_NAMES.get(int(c), str(c))] = {"ap50": float(b.ap50[i]), "ap50_95": float(b.ap[i])}
    return {
        "mAP50": float(b.map50),
        "mAP50_95": float(b.map),
        "AP75": float(b.map75),
        "precision": float(b.mp),
        "recall": float(b.mr),
        "per_class": per_class,
        "speed_ms_per_img": {k: round(float(v), 3) for k, v in m.speed.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--no-per-camera", action="store_true")
    args = ap.parse_args()

    model = YOLO(str(args.weights))
    n_params = sum(p.numel() for p in model.model.parameters())
    report = {"name": args.name, "weights": str(args.weights), "task": model.task, "split": args.split,
              "imgsz": args.imgsz, "params": n_params, "results": {}}

    with tempfile.TemporaryDirectory() as td:
        cams = {} if args.no_per_camera else camera_yamls(args.data, args.split, Path(td))
        for nms_free in (True, False):
            mode = "nms_free" if nms_free else "nms"
            res = {"all": run_val(model, args.data, args.split, args.imgsz, args.batch, nms_free, Path(td))}
            for cam, y in cams.items():
                res[cam] = run_val(model, y, args.split, args.imgsz, args.batch, nms_free, Path(td))
            report["results"][mode] = res

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.json").write_text(json.dumps(report, indent=2))

    summary = args.out / "summary.csv"
    new = not summary.exists()
    with open(summary, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["name", "task", "imgsz", "params", "mode", "subset", "mAP50", "mAP50_95", "AP75",
                        "AP50_empty", "AP50_occupied", "inference_ms"])
        for mode, res in report["results"].items():
            for subset, r in res.items():
                pc = r["per_class"]
                w.writerow([args.name, model.task, args.imgsz, n_params, mode, subset,
                            round(r["mAP50"], 4), round(r["mAP50_95"], 4), round(r["AP75"], 4),
                            round(pc.get("empty_spot", {}).get("ap50", float("nan")), 4),
                            round(pc.get("occupied_spot", {}).get("ap50", float("nan")), 4),
                            r["speed_ms_per_img"].get("inference")])
    for mode, res in report["results"].items():
        r = res["all"]
        print(f"{args.name} [{mode}] mAP50={r['mAP50']:.4f} mAP50-95={r['mAP50_95']:.4f} AP75={r['AP75']:.4f} "
              f"inference={r['speed_ms_per_img'].get('inference')} ms/img")
    print("saved", args.out / f"{args.name}.json")


if __name__ == "__main__":
    main()
