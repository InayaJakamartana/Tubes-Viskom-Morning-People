#!/usr/bin/env python
"""Merge MetaPKLot (PKLot + CNRPark-EXT) and ACPDS into one YOLO detection dataset with two classes.

    0 = empty_spot, 1 = occupied_spot.
    --format hbb (default): horizontal boxes, `class cx cy w h` (normalized)
    --format obb:           rotated boxes, `class x1 y1 x2 y2 x3 y3 x4 y4` (normalized corners)

Facts this script relies on (checked on the real files, see data/SOURCES.md):
  * MetaPKLot spots JSON (COCO style): images[{id, file_name, width, height, annotationsRectangle, ...}],
    annotations[{image_id, category_id (0 empty, 1 occupied), segmentation, bbox [x, y, w, h], ...}].
  * annotationsRectangle = [x, y, w, h] is the region where every stall is labeled. We CROP each image to it, so the
    model never sees unlabeled stalls as background (PUCPR: rows above y=140 are unlabeled).
  * ACPDS annotations.json: {train|valid|test: {file_names, rois_list (4 normalized points per stall),
    occupancy_list (true = occupied)}}, images in images/.

Splits (nothing is split at random by image):
  * MetaPKLot cameras: frames are thinned evenly in time, then whole DAYS go to train / val / test_days.
  * --holdout-cnr cameras: every frame goes to test_cnr_holdout (unseen cameras).
  * ACPDS: its own train -> train (repeated), valid -> val, test -> test_acpds (unseen lots).

Output (all paths in the list files are absolute):
  <out>/images/all/*.jpg, <out>/labels/all/*.txt, <out>/{train,val,test_days,test_cnr_holdout,test_acpds}.txt,
  <out>/dataset.yaml, <out>/eval_<split>.yaml, <out>/manifest.csv, <out>/stats.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

META_REPO = "DSBD-Research/MetaPKLot-Dataset"
CLASS_NAMES = {0: "empty_spot", 1: "occupied_spot"}
PKLOT_CAMERAS = ("pucpr", "ufpr04", "ufpr05")
CNR_CAMERAS = tuple(f"camera{i}" for i in range(1, 10))
SPLITS = ("train", "val", "test_days", "test_cnr_holdout", "test_acpds")
STAMP = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})_(\d{2})")


# --------------------------------------------------------------------------------------------- helpers
def archive_rel(dataset: str, cam: str) -> str:
    if dataset == "pklot":
        return f"annotations/original/spots/PKLot/{cam}_spots.tar.xz"
    return f"annotations/original/spots/CNRPark-EXT/cnr-camera-{cam.removeprefix('camera')}_spots.tar.xz"


class Fetcher:
    """Returns a local path for a repo-relative file, downloading it from Hugging Face when allowed."""

    def __init__(self, root: Path, download: bool):
        self.root, self.download = Path(root), download
        self.errors: Counter = Counter()
        self.first_errors: list[str] = []

    def get(self, rel: str) -> Path | None:
        p = self.root / rel
        if p.exists():
            return p
        if not self.download:
            self.errors["not_on_disk"] += 1
            return None
        try:
            from huggingface_hub import hf_hub_download

            return Path(hf_hub_download(META_REPO, rel, repo_type="dataset", local_dir=str(self.root)))
        except Exception as e:  # missing in repo (removed image), network error, ...
            self.errors[type(e).__name__] += 1
            if len(self.first_errors) < 3:
                self.first_errors.append(f"{rel}: {type(e).__name__}: {str(e)[:120]}")
            return None


def read_json_from_tar(path: Path) -> dict:
    with tarfile.open(path) as t:
        member = next(m for m in t.getmembers() if m.isfile() and m.name.endswith(".json"))
        return json.load(t.extractfile(member))


def stamp_of(img: dict) -> tuple[str, str] | None:
    """(day, hhmmss) from the FILE NAME (folder dates are known to be wrong in a few PKLot places)."""
    m = STAMP.search(img.get("file_name", ""))
    if m:
        return m.group(1), "".join(m.groups()[1:])
    d, t = img.get("date"), img.get("time")
    if d and t and len(d) == 3 and len(t) == 3:
        return "%04d-%02d-%02d" % tuple(d), "%02d%02d%02d" % tuple(t)
    return None


def thin(frames: list, n: int) -> list:
    """n evenly spaced items (frames must be sorted in time)."""
    if n <= 0 or n >= len(frames):
        return frames
    return [frames[int(i * len(frames) / n)] for i in range(n)]


def assign_days(days, fractions, rng: random.Random) -> dict[str, str]:
    days = sorted(days)
    rng.shuffle(days)
    n = len(days)
    n_val = max(1, round(n * fractions[1])) if n >= 3 else 0
    n_test = max(1, round(n * fractions[2])) if n >= 3 else 0
    out = {}
    for i, d in enumerate(days):
        out[d] = "val" if i < n_val else ("test_days" if i < n_val + n_test else "train")
    return out


def hbb(x0, y0, x1, y1, W, H, min_px=3.0, min_keep=0.5):
    """Clip a box to the image; return normalized (cx, cy, w, h) or None if it is too small or mostly outside."""
    w0, h0 = x1 - x0, y1 - y0
    if w0 <= 0 or h0 <= 0:
        return None
    cx0, cy0, cx1, cy1 = max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)
    cw, ch = cx1 - cx0, cy1 - cy0
    if cw < min_px or ch < min_px or cw * ch < min_keep * w0 * h0:
        return None
    return ((cx0 + cx1) / 2 / W, (cy0 + cy1) / 2 / H, cw / W, ch / H)


def box_of(a: dict):
    b = a.get("bbox")
    if b and len(b) == 4:
        x, y, w, h = b
        return x, y, x + w, y + h
    seg = a.get("segmentation")
    if isinstance(seg, list) and seg and isinstance(seg[0], list) and len(seg[0]) >= 6:
        xs, ys = seg[0][0::2], seg[0][1::2]
        return min(xs), min(ys), max(xs), max(ys)
    return None


def quad_of(a: dict):
    """4 corners of a stall in pixels: the segmentation if it has 4 points, else the rotated rect, else the bbox."""
    seg = a.get("segmentation")
    if isinstance(seg, list) and seg and isinstance(seg[0], list) and len(seg[0]) == 8:
        p = seg[0]
        return [(p[0], p[1]), (p[2], p[3]), (p[4], p[5]), (p[6], p[7])]
    rr = a.get("best_rotated_rect")
    if rr and len(rr) == 3:
        (cx, cy), (w, h), ang = rr
        t = math.radians(ang)
        c, s_ = math.cos(t), math.sin(t)
        pts = []
        for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
            pts.append((cx + dx * c - dy * s_, cy + dx * s_ + dy * c))
        return pts
    b = box_of(a)
    if b is None:
        return None
    x0, y0, x1, y1 = b
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def label_line(cls: int, quad, W: float, H: float, fmt: str, min_px: float = 3.0):
    """One YOLO label line for a stall given as 4 corners in pixels of a W x H image, or None if dropped.
    The keep rule (at least half the box inside, at least min_px) is the same for both formats."""
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    r = hbb(min(xs), min(ys), max(xs), max(ys), W, H, min_px=min_px)
    if r is None:
        return None
    if fmt == "hbb":
        return f"{cls} {r[0]:.6f} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f}"
    pts = " ".join(f"{min(max(x / W, 0.0), 1.0):.6f} {min(max(y / H, 0.0), 1.0):.6f}" for x, y in quad)
    return f"{cls} {pts}"


class Writer:
    def __init__(self, out: Path):
        self.out = Path(out)
        (self.out / "images" / "all").mkdir(parents=True, exist_ok=True)
        (self.out / "labels" / "all").mkdir(parents=True, exist_ok=True)
        self.rows: list[dict] = []
        self.skipped: Counter = Counter()

    def save(self, name: str, img: Image.Image, lines: list[str], split: str, meta: dict) -> None:
        img_path = self.out / "images" / "all" / f"{name}.jpg"
        img.save(img_path, quality=92)
        (self.out / "labels" / "all" / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        c = Counter(int(line.split()[0]) for line in lines)
        self.rows.append(dict(meta, name=name, split=split, path=str(img_path.resolve()),
                              boxes=len(lines), empty=c[0], occupied=c[1], width=img.width, height=img.height))


def fit(img: Image.Image, maxside: int) -> Image.Image:
    s = min(1.0, maxside / max(img.size))
    return img if s >= 1.0 else img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)


# --------------------------------------------------------------------------------------------- MetaPKLot
def build_meta(args, fetch: Fetcher, wr: Writer) -> None:
    holdout = set(args.holdout_cnr)
    for dataset, cams in (("pklot", PKLOT_CAMERAS), ("cnr", CNR_CAMERAS)):
        for cam in cams:
            if args.only and cam not in args.only:
                continue
            arch = fetch.get(archive_rel(dataset, cam))
            if arch is None:
                print(f"[{cam}] annotation archive not available, skipped")
                continue
            j = read_json_from_tar(arch)
            cat_map = {c["id"]: (0 if "empty" in c["name"].lower() else 1) for c in j["categories"]}
            by_img: dict[int, list] = defaultdict(list)
            for a in j["annotations"]:
                by_img[a["image_id"]].append(a)
            frames = []
            for im in j["images"]:
                st = stamp_of(im)
                if st is not None and im["id"] in by_img:
                    frames.append((st, im))
            frames.sort(key=lambda t: t[0])
            budget = args.pklot_per_camera if dataset == "pklot" else args.cnr_per_camera
            if args.limit:
                budget = min(budget, args.limit)
            picked = thin(frames, budget)

            if cam in holdout:
                day_split = {}
                fixed = "test_cnr_holdout"
            else:
                day_split = assign_days({st[0] for st, _ in picked}, args.fractions, random.Random(f"{args.seed}-{cam}"))
                fixed = None

            with ThreadPoolExecutor(args.workers) as ex:  # prefetch
                list(ex.map(fetch.get, [im["file_name"] for _, im in picked]))

            kept = Counter()
            for (day, hms), im in picked:
                split = fixed or day_split[day]
                p = fetch.get(im["file_name"])
                if p is None:
                    wr.skipped[f"{cam}:image_missing"] += 1
                    continue
                try:
                    pil = Image.open(p)
                    pil.load()
                except Exception:
                    wr.skipped[f"{cam}:image_unreadable"] += 1
                    continue
                W, H = pil.size
                rx, ry, rw, rh = [int(round(v)) for v in (im.get("annotationsRectangle") or [0, 0, W, H])]
                rx, ry = max(0, rx), max(0, ry)
                rw, rh = min(rw, W - rx), min(rh, H - ry)
                if rw <= 0 or rh <= 0:
                    wr.skipped[f"{cam}:bad_rectangle"] += 1
                    continue
                crop = pil.crop((rx, ry, rx + rw, ry + rh)).convert("RGB")
                lines = []
                for a in by_img[im["id"]]:
                    q = quad_of(a)
                    if q is None:
                        continue
                    line = label_line(cat_map.get(a["category_id"], 1), [(x - rx, y - ry) for x, y in q], rw, rh, args.format)
                    if line is None:
                        wr.skipped[f"{cam}:box_dropped"] += 1
                        continue
                    lines.append(line)
                if not lines:
                    wr.skipped[f"{cam}:no_boxes"] += 1
                    continue
                name = f"{dataset}_{cam}_{day}_{hms}"
                wr.save(name, fit(crop, args.maxside), lines, split,
                        dict(source=dataset, camera=cam, day=day, crop=f"{rx},{ry},{rw},{rh}"))
                kept[split] += 1
            print(f"[{cam}] frames={len(frames)} picked={len(picked)} kept={dict(kept)}")
            del j, by_img, frames, picked


# --------------------------------------------------------------------------------------------- ACPDS
def build_acpds(args, wr: Writer) -> None:
    root = Path(args.acpds_root)
    ann = json.loads((root / "annotations.json").read_text(encoding="utf-8"))
    odd_exif = 0
    for src_split, dst in (("train", "train"), ("valid", "val"), ("test", "test_acpds")):
        d = ann[src_split]
        for fn, rois, occ in zip(d["file_names"], d["rois_list"], d["occupancy_list"]):
            p = root / "images" / fn
            try:
                pil = Image.open(p)
                pil.load()
            except Exception:
                wr.skipped["acpds:image_unreadable"] += 1
                continue
            if pil.getexif().get(274, 1) not in (None, 1):
                odd_exif += 1  # labels were drawn on the stored pixels, so we do NOT rotate
            W, H = pil.size
            pts_max = max(max(abs(x), abs(y)) for roi in rois for x, y in roi) if rois else 0
            scale_x, scale_y = (1.0, 1.0) if pts_max <= 1.5 else (1.0 / W, 1.0 / H)  # normalized or pixel coords
            lines = []
            for roi, o in zip(rois, occ):
                quad = [(pt[0] * scale_x, pt[1] * scale_y) for pt in roi]
                line = label_line(1 if o else 0, quad, 1.0, 1.0, args.format, min_px=0.003) if len(quad) == 4 else None
                if line is None:
                    wr.skipped["acpds:box_dropped"] += 1
                    continue
                lines.append(line)
            if not lines:
                wr.skipped["acpds:no_boxes"] += 1
                continue
            wr.save(f"acpds_{Path(fn).stem}", fit(pil.convert("RGB"), args.maxside), lines, dst,
                    dict(source="acpds", camera="acpds", day="", crop=""))
    print(f"[acpds] images with an EXIF orientation other than 1: {odd_exif}")


# --------------------------------------------------------------------------------------------- outputs
def write_outputs(args, wr: Writer) -> dict:
    out = Path(args.out).resolve()
    lists: dict[str, list[str]] = {s: [] for s in SPLITS}
    for r in wr.rows:
        reps = args.acpds_repeat if (r["split"] == "train" and r["source"] == "acpds") else 1
        lists[r["split"]].extend([r["path"]] * reps)
    random.Random(args.seed).shuffle(lists["train"])
    for s, paths in lists.items():
        (out / f"{s}.txt").write_text("\n".join(paths) + ("\n" if paths else ""), encoding="utf-8")

    names = "\n".join(f"  {k}: {v}" for k, v in CLASS_NAMES.items())
    (out / "dataset.yaml").write_text(
        f"path: {out}\ntrain: {out / 'train.txt'}\nval: {out / 'val.txt'}\nnames:\n{names}\n", encoding="utf-8")
    for s in SPLITS[1:]:
        if lists[s]:
            (out / f"eval_{s}.yaml").write_text(
                f"path: {out}\ntrain: {out / 'train.txt'}\nval: {out / (s + '.txt')}\nnames:\n{names}\n", encoding="utf-8")

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["name", "split", "source", "camera", "day", "crop", "boxes", "empty", "occupied", "width", "height", "path"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in wr.rows:
            w.writerow({k: r.get(k, "") for k in cols})

    stats: dict = {"seed": args.seed, "settings": {k: v for k, v in vars(args).items() if k != "fractions"},
                   "fractions": args.fractions, "skipped": dict(wr.skipped), "splits": {}}
    for s in SPLITS:
        rows = [r for r in wr.rows if r["split"] == s]
        stats["splits"][s] = dict(
            images=len(rows), list_lines=len(lists[s]), boxes=sum(r["boxes"] for r in rows),
            empty=sum(r["empty"] for r in rows), occupied=sum(r["occupied"] for r in rows),
            by_camera=dict(Counter(r["camera"] for r in rows)),
            days=sorted({r["day"] for r in rows if r["day"]}) if s != "train" else len({r["day"] for r in rows if r["day"]}))
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    # Safety check: a day must never appear in two of train / val / test_days for the same camera.
    seen: dict[tuple, str] = {}
    for r in wr.rows:
        if r["source"] in ("pklot", "cnr") and r["split"] in ("train", "val", "test_days"):
            k = (r["camera"], r["day"])
            assert seen.setdefault(k, r["split"]) == r["split"], f"day leaked across splits: {k}"
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta-root", default=None, help="folder that mirrors the MetaPKLot repo (images + annotations/)")
    ap.add_argument("--acpds-root", default=None, help="folder with annotations.json and images/")
    ap.add_argument("--download", action="store_true", help="download missing MetaPKLot files from Hugging Face")
    ap.add_argument("--format", choices=["hbb", "obb"], default="hbb", help="horizontal or rotated box labels")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pklot-per-camera", type=int, default=900)
    ap.add_argument("--cnr-per-camera", type=int, default=300)
    ap.add_argument("--holdout-cnr", nargs="*", default=["camera3", "camera8"])
    ap.add_argument("--acpds-repeat", type=int, default=3, help="how many times ACPDS train images appear in train.txt")
    ap.add_argument("--fractions", type=float, nargs=3, default=[0.7, 0.15, 0.15], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--maxside", type=int, default=1280)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", nargs="*", default=None, help="only these cameras (pucpr, camera3, ...)")
    ap.add_argument("--limit", type=int, default=0, help="cap frames per camera (for tests)")
    args = ap.parse_args()

    wr = Writer(Path(args.out))
    fetch = None
    if args.meta_root:
        fetch = Fetcher(Path(args.meta_root), args.download)
        build_meta(args, fetch, wr)
    if args.acpds_root:
        build_acpds(args, wr)
    stats = write_outputs(args, wr)

    print("\n==== summary ====")
    for s, v in stats["splits"].items():
        print(f"{s:18s} images={v['images']:5d} lines={v['list_lines']:5d} boxes={v['boxes']:7d} "
              f"empty={v['empty']:6d} occupied={v['occupied']:6d}")
    if wr.skipped:
        print("skipped:", dict(wr.skipped))
    if fetch and fetch.errors:
        print("fetch problems:", dict(fetch.errors), fetch.first_errors)
    print("wrote", Path(args.out).resolve())


if __name__ == "__main__":
    main()
