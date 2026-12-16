#!/usr/bin/env python3
"""Dataset preparation: frame extraction, synthetic data, label checks, train/val/test split.

  python training/prepare_data.py extract --every 10        # data/raw/*.mp4 -> data/processed/all/images
  python training/prepare_data.py synth --n 400             # synthetic labelled corridor images (smoke test)
  python training/prepare_data.py split                     # validate labels + 70/20/10 split + dataset.yaml

Label them with any YOLO-format tool (Label Studio, CVAT, Roboflow, labelImg) into
data/processed/all/labels/<same-name>.txt, then run `split`.
"""
import argparse, random, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
ALL_IMG, ALL_LBL = PROC / "all" / "images", PROC / "all" / "labels"
VIDEO_EXT, IMG_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}, {".jpg", ".jpeg", ".png", ".bmp"}


def cmd_extract(a):
    import cv2
    ALL_IMG.mkdir(parents=True, exist_ok=True); ALL_LBL.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(RAW.iterdir()):
        if f.suffix.lower() in IMG_EXT:
            shutil.copy(f, ALL_IMG / f.name); n += 1
        elif f.suffix.lower() in VIDEO_EXT:
            cap, i = cv2.VideoCapture(str(f)), 0
            while True:
                ok, fr = cap.read()
                if not ok: break
                if i % a.every == 0:
                    if a.max_side and max(fr.shape[:2]) > a.max_side:
                        k = a.max_side / max(fr.shape[:2]); fr = cv2.resize(fr, None, fx=k, fy=k)
                    cv2.imwrite(str(ALL_IMG / f"{f.stem}_{i:06d}.jpg"), fr); n += 1
                i += 1
            cap.release()
    print(f"extracted {n} images -> {ALL_IMG}\nNow label them (YOLO txt) into {ALL_LBL}")


def cmd_synth(a):
    import cv2
    from backend.config import Config
    from backend.camera_stream import SyntheticScene
    cfg = Config(); sc = SyntheticScene(cfg); rng = random.Random(a.seed)
    names = ["box", "barrel", "cabinet", "crate"]
    ALL_IMG.mkdir(parents=True, exist_ok=True); ALL_LBL.mkdir(parents=True, exist_ok=True)
    sizes = {"box": (.6, .5), "barrel": (.45, .9), "cabinet": (.6, 1.7), "crate": (.5, .25)}
    hues = {"box": 12, "barrel": 88, "cabinet": 140, "crate": 32}
    for i in range(a.n):
        obs = []
        for _ in range(rng.randint(1, 4)):
            nm = rng.choice(names); w, h = sizes[nm]
            obs.append(dict(name=nm, x=rng.uniform(-1.2, 1.2), z=rng.uniform(1.8, 9.0), w=w * rng.uniform(.8, 1.3),
                            h=h * rng.uniform(.8, 1.3), d=.5, color=sc._hsv(hues[nm] + rng.randint(-4, 4))))
        img, truth = sc.render_obstacles(obs)
        lines = []
        for o in truth:
            H = cfg.cam_height_m
            x1 = cfg.cx + (o["x"] - o["w"] / 2) * cfg.fx / o["z"]; x2 = cfg.cx + (o["x"] + o["w"] / 2) * cfg.fx / o["z"]
            y2 = cfg.cy + H * cfg.fy / o["z"]; y1 = cfg.cy + (H - o["h"]) * cfg.fy / o["z"]
            x1, x2, y1, y2 = max(x1, 0), min(x2, cfg.width), max(y1, 0), min(y2, cfg.height)
            if x2 - x1 < 6 or y2 - y1 < 6: continue
            cx, cy, w, h = (x1 + x2) / 2 / cfg.width, (y1 + y2) / 2 / cfg.height, (x2 - x1) / cfg.width, (y2 - y1) / cfg.height
            lines.append(f"{names.index(o['name'])} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        if not lines: continue
        cv2.imwrite(str(ALL_IMG / f"synth_{i:05d}.jpg"), img); (ALL_LBL / f"synth_{i:05d}.txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {a.n} synthetic images + labels to {PROC/'all'}")


def check_label(path: Path, ncls: int):
    problems = []
    for ln, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip(): continue
        p = line.split()
        try:
            c, vals = int(p[0]), [float(v) for v in p[1:]]
            assert len(vals) == 4 and all(0 <= v <= 1 for v in vals) and vals[2] > 0 and vals[3] > 0 and 0 <= c < ncls
        except Exception:
            problems.append(f"{path.name}:{ln}: '{line}'")
    return problems


def cmd_split(a):
    import yaml_lite
    names = yaml_lite.read_names(ROOT / "training" / "dataset.yaml"); ncls = len(names)
    imgs = sorted(p for p in ALL_IMG.glob("*") if p.suffix.lower() in IMG_EXT)
    good, bad, unlabelled = [], [], 0
    for im in imgs:
        lb = ALL_LBL / (im.stem + ".txt")
        if not lb.exists(): unlabelled += 1; continue
        pr = check_label(lb, ncls)
        (bad.extend(pr) if pr else good.append(im))
    print(f"{len(imgs)} images | {len(good)} valid | {unlabelled} unlabelled (skipped) | {len(bad)} invalid label lines")
    for b in bad[:10]: print("  bad:", b)
    if not good: sys.exit("nothing to split")
    rng = random.Random(a.seed); rng.shuffle(good)
    n = len(good); nv, nt = int(n * a.val), int(n * a.test)
    parts = {"val": good[:nv], "test": good[nv:nv + nt], "train": good[nv + nt:]}
    for sp in parts:
        for d in ("images", "labels"):
            shutil.rmtree(PROC / d / sp, ignore_errors=True); (PROC / d / sp).mkdir(parents=True)
    for sp, items in parts.items():
        for im in items:
            shutil.copy(im, PROC / "images" / sp / im.name); shutil.copy(ALL_LBL / (im.stem + ".txt"), PROC / "labels" / sp / (im.stem + ".txt"))
        print(f"  {sp}: {len(items)}")
    yaml_lite.set_path(ROOT / "training" / "dataset.yaml", str(PROC))
    print("dataset.yaml updated ->", ROOT / "training" / "dataset.yaml")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract"); e.add_argument("--every", type=int, default=10); e.add_argument("--max-side", type=int, default=1280); e.set_defaults(f=cmd_extract)
    s = sp.add_parser("synth"); s.add_argument("--n", type=int, default=400); s.add_argument("--seed", type=int, default=0); s.set_defaults(f=cmd_synth)
    t = sp.add_parser("split"); t.add_argument("--val", type=float, default=.2); t.add_argument("--test", type=float, default=.1); t.add_argument("--seed", type=int, default=0); t.set_defaults(f=cmd_split)
    a = ap.parse_args(); a.f(a)
