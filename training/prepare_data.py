#!/usr/bin/env python3
"""Dataset preparation: frame extraction -> (annotate externally) -> split -> validate.

  1. extract : pull sharp, de-duplicated frames out of phone videos in data/raw/
  2. (label the images in data/raw/frames with CVAT / Roboflow / labelImg, export YOLO .txt
      files into data/raw/labels, same file stem as the image)
  3. split   : copy labelled pairs into data/processed/{images,labels}/{train,val,test}
  4. check   : validate every label file (class ids, normalised coordinates, orphans)

Examples
  python training/prepare_data.py extract --fps 3
  python training/prepare_data.py split --val 0.15 --test 0.05
  python training/prepare_data.py check
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
YAML = Path(__file__).with_name("dataset.yaml")
IMG_EXT = {".jpg", ".jpeg", ".png"}
VID_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def extract(args) -> None:
    out = RAW / "frames"
    out.mkdir(parents=True, exist_ok=True)
    vids = [p for p in sorted(RAW.iterdir()) if p.suffix.lower() in VID_EXT]
    if not vids:
        sys.exit(f"no videos found in {RAW}")
    total = 0
    for v in vids:
        cap = cv2.VideoCapture(str(v))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(int(round(src_fps / args.fps)), 1)
        i = kept = 0
        last_small = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
                small = cv2.resize(gray, (32, 24)).astype("float32")
                dup = last_small is not None and float(abs(small - last_small).mean()) < args.min_diff
                if sharp >= args.min_sharpness and not dup:
                    cv2.imwrite(str(out / f"{v.stem}_{i:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    last_small, kept = small, kept + 1
            i += 1
        cap.release()
        print(f"{v.name}: kept {kept} frames")
        total += kept
    print(f"{total} frames -> {out}\nNow label them and export YOLO txt files to {RAW / 'labels'}")


def split(args) -> None:
    random.seed(args.seed)
    frames = RAW / "frames"
    labels = RAW / "labels"
    imgs = [p for p in sorted(frames.glob("*")) if p.suffix.lower() in IMG_EXT]
    pairs = [(p, labels / f"{p.stem}.txt") for p in imgs if (labels / f"{p.stem}.txt").exists()]
    if not pairs:
        sys.exit(f"no labelled images: need {frames}/*.jpg with matching {labels}/*.txt")
    random.shuffle(pairs)
    n = len(pairs)
    n_val, n_test = int(n * args.val), int(n * args.test)
    parts = {"val": pairs[:n_val], "test": pairs[n_val:n_val + n_test], "train": pairs[n_val + n_test:]}
    if PROC.exists() and args.clean:
        shutil.rmtree(PROC)
    for name, items in parts.items():
        (PROC / "images" / name).mkdir(parents=True, exist_ok=True)
        (PROC / "labels" / name).mkdir(parents=True, exist_ok=True)
        for img, lab in items:
            shutil.copy2(img, PROC / "images" / name / img.name)
            shutil.copy2(lab, PROC / "labels" / name / lab.name)
        print(f"{name}: {len(items)}")
    check(args)


def check(_args) -> None:
    nc = len(yaml.safe_load(YAML.read_text())["names"])
    problems = 0
    for split_name in ("train", "val", "test"):
        idir, ldir = PROC / "images" / split_name, PROC / "labels" / split_name
        if not idir.exists():
            continue
        count = boxes = 0
        for img in idir.glob("*"):
            if img.suffix.lower() not in IMG_EXT:
                continue
            count += 1
            lab = ldir / f"{img.stem}.txt"
            if not lab.exists():
                print(f"[{split_name}] missing label: {img.name}")
                problems += 1
                continue
            for ln, line in enumerate(lab.read_text().splitlines(), 1):
                parts = line.split()
                try:
                    cls, *xywh = int(parts[0]), *map(float, parts[1:])
                    assert len(xywh) == 4 and 0 <= cls < nc and all(0.0 <= v <= 1.0 for v in xywh) and xywh[2] > 0 and xywh[3] > 0
                except (ValueError, AssertionError, IndexError):
                    print(f"[{split_name}] bad label {lab.name}:{ln}: {line!r}")
                    problems += 1
                    continue
                boxes += 1
        print(f"{split_name}: {count} images, {boxes} boxes")
    print("OK" if not problems else f"{problems} problem(s) found")
    if problems:
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--fps", type=float, default=3.0)
    e.add_argument("--min-sharpness", type=float, default=60.0)
    e.add_argument("--min-diff", type=float, default=4.0, help="mean abs diff on 32x24 thumbnails to count as new")
    e.set_defaults(fn=extract)
    s = sub.add_parser("split")
    s.add_argument("--val", type=float, default=0.15)
    s.add_argument("--test", type=float, default=0.05)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--clean", action="store_true", help="wipe data/processed first")
    s.set_defaults(fn=split)
    c = sub.add_parser("check")
    c.set_defaults(fn=check)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
