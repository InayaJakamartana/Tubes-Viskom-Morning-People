"""Day-based train/val/test splits for the original PKLot release.

Rules (project.md):
- every frame of one day goes to exactly one split (never split by image);
- subsample to a budget by camera and day, not randomly;
- fixed, logged seed; the lists are committed under data/splits/.

Schemes
  main     : per camera, days are dealt to train/val/test (stratified by the
             day's weather), so every camera appears in every split.
  holdout  : --holdout-camera X puts all of camera X in test (generalization
             test); the other cameras' days are split into train/val.

Output (in --out):
  train.txt, val.txt, test.txt   one relative jpg path per line
  meta.json                      seed, arguments, days and counts per split

Usage
  python make_splits.py --root /content/PKLot/PKLot --out splits/main --budget 5000 --seed 0
  python make_splits.py --root /content/PKLot/PKLot --out splits/holdout_UFPR05 --holdout-camera UFPR05
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from pklot_common import CAMERAS, Frame, label_coverage, scan_frames

SPLITS = ("train", "val", "test")


def allocate(sizes: dict, total: int) -> dict:
    """Split `total` across groups as evenly as possible, capped by each group's size (water filling)."""
    quota = {k: 0 for k in sizes}
    remaining = total
    open_groups = [k for k in sorted(sizes) if sizes[k] > 0]
    while remaining > 0 and open_groups:
        share = max(1, remaining // len(open_groups))
        for k in list(open_groups):
            take = min(share, sizes[k] - quota[k], remaining)
            quota[k] += take
            remaining -= take
            if quota[k] >= sizes[k]:
                open_groups.remove(k)
            if remaining == 0:
                break
    return quota


def even_take(items: list, k: int) -> list:
    """k items spread evenly over a time-sorted list (keeps temporal diversity, no randomness)."""
    if k >= len(items):
        return list(items)
    if k <= 0:
        return []
    step = len(items) / k
    return [items[int(i * step + step / 2)] for i in range(k)]


def deal_days(days_by_weather: dict, fractions: dict, rng: random.Random) -> dict:
    """Shuffle days per weather and deal them to splits by fraction. Each split gets >= 1 day when possible."""
    out = {s: [] for s in fractions}
    for weather in sorted(days_by_weather):
        days = sorted(days_by_weather[weather])
        rng.shuffle(days)
        n = len(days)
        cut = {}
        acc = 0.0
        names = list(fractions)
        for s in names[:-1]:
            acc += fractions[s]
            cut[s] = round(acc * n)
        start = 0
        for s in names[:-1]:
            out[s].extend(days[start:cut[s]])
            start = cut[s]
        out[names[-1]].extend(days[start:])
    # guarantee every split has at least one day if the camera has enough days
    for s in fractions:
        if not out[s]:
            donor = max(out, key=lambda k: len(out[k]))
            if len(out[donor]) > 1:
                out[s].append(out[donor].pop())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path, help="PKLot root containing PUCPR/, UFPR04/, UFPR05/")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--budget", type=int, default=5000, help="total images across all splits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fractions", type=float, nargs=3, default=(0.70, 0.15, 0.15), metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--exclude-cameras", nargs="*", default=[], choices=CAMERAS)
    ap.add_argument("--holdout-camera", choices=CAMERAS, default=None)
    ap.add_argument("--min-labeled-frac", type=float, default=0.9,
                    help="drop frames where fewer than this fraction of spaces have a known occupied flag")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    scanned = [f for f in scan_frames(args.root) if f.camera not in args.exclude_cameras]
    if not scanned:
        raise SystemExit(f"No jpg+xml pairs found under {args.root}")
    frames, dropped = [], Counter()
    for f in scanned:
        n, known = label_coverage(args.root / f.rel_xml)
        if n == 0 or known / n < args.min_labeled_frac:
            dropped[f.camera] += 1
        else:
            frames.append(f)
    print(f"frames found: {len(scanned)}  dropped (<{args.min_labeled_frac:.0%} of spaces labeled): {dict(dropped)}")

    # day -> frames, and each (camera, day)'s majority weather
    by_cam_day: dict[tuple, list[Frame]] = defaultdict(list)
    for f in frames:
        by_cam_day[(f.camera, f.day)].append(f)
    for v in by_cam_day.values():
        v.sort(key=lambda f: f.stem)

    cameras = sorted({f.camera for f in frames})
    fr = dict(zip(SPLITS, args.fractions))

    # 1. assign days to splits
    day_split: dict[tuple, str] = {}
    for cam in cameras:
        days_by_weather = defaultdict(list)
        for (c, day), fs in by_cam_day.items():
            if c == cam:
                weather = Counter(f.weather for f in fs).most_common(1)[0][0]
                days_by_weather[weather].append(day)
        if args.holdout_camera:
            if cam == args.holdout_camera:
                dealt = {"test": [d for ds in days_by_weather.values() for d in ds]}
            else:
                tv = fr["train"] + fr["val"]
                dealt = deal_days(days_by_weather, {"train": fr["train"] / tv, "val": fr["val"] / tv}, rng)
        else:
            dealt = deal_days(days_by_weather, fr, rng)
        for s, days in dealt.items():
            for d in days:
                day_split[(cam, d)] = s

    # A day shared by two cameras must still land in one split per camera; the same
    # calendar day on different cameras shows different lots, so that is not leakage.

    # 2. budget: equal share per camera, then per split by fraction, then per day
    cam_quota = allocate({c: sum(len(v) for k, v in by_cam_day.items() if k[0] == c) for c in cameras}, args.budget)
    selected: dict[str, list[Frame]] = {s: [] for s in SPLITS}
    for cam in cameras:
        split_sizes = {
            s: sum(len(v) for k, v in by_cam_day.items() if k[0] == cam and day_split[k] == s) for s in SPLITS
        }
        if args.holdout_camera and cam == args.holdout_camera:
            split_q = {"train": 0, "val": 0, "test": min(cam_quota[cam], split_sizes["test"])}
        elif args.holdout_camera:
            tv = fr["train"] + fr["val"]
            split_q = {"train": round(cam_quota[cam] * fr["train"] / tv), "test": 0}
            split_q["val"] = cam_quota[cam] - split_q["train"]
        else:
            split_q = {"train": round(cam_quota[cam] * fr["train"]), "val": round(cam_quota[cam] * fr["val"])}
            split_q["test"] = cam_quota[cam] - split_q["train"] - split_q["val"]
        for s in SPLITS:
            day_keys = sorted(k for k in by_cam_day if k[0] == cam and day_split[k] == s)
            day_q = allocate({k: len(by_cam_day[k]) for k in day_keys}, min(split_q[s], split_sizes[s]))
            for k in day_keys:
                selected[s].extend(even_take(by_cam_day[k], day_q[k]))

    # 3. sanity: no day key in two splits
    seen: dict[tuple, str] = {}
    for s, fs in selected.items():
        for f in fs:
            key = (f.camera, f.day)
            assert seen.setdefault(key, s) == s, f"day {key} in two splits"

    args.out.mkdir(parents=True, exist_ok=True)
    meta = {
        "seed": args.seed,
        "budget": args.budget,
        "fractions": fr,
        "exclude_cameras": args.exclude_cameras,
        "holdout_camera": args.holdout_camera,
        "min_labeled_frac": args.min_labeled_frac,
        "scanned_frames": len(scanned),
        "dropped_low_label_coverage": dict(dropped),
        "available_frames": len(frames),
        "splits": {},
    }
    for s in SPLITS:
        fs = sorted(selected[s], key=lambda f: f.rel_jpg)
        (args.out / f"{s}.txt").write_text("".join(f.rel_jpg + "\n" for f in fs), encoding="utf-8")
        meta["splits"][s] = {
            "images": len(fs),
            "per_camera": dict(Counter(f.camera for f in fs)),
            "per_weather": dict(Counter(f.weather for f in fs)),
            "days": sorted({f"{f.camera}/{f.day}" for f in fs}),
        }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    for s in SPLITS:
        m = meta["splits"][s]
        print(f"{s:5s} {m['images']:5d} images  {len(m['days']):3d} days  cameras={m['per_camera']}  weather={m['per_weather']}")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
