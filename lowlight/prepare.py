"""Convert the raw ExDark zip into a YOLO dataset with a stratified train/val/test split.

Run: python -m lowlight.prepare [--zip data/raw/ExDark.zip]
     python -m lowlight.prepare --zip /kaggle/input/exdark   (an unzipped folder works too)
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .config import CLASSES, DATASET_YAML, RAW, SPLITS, YOLO
from .labels import write_labels

SPLIT_FRAC = {"train": 0.80, "val": 0.10, "test": 0.10}  # ~ the competition's 5910/733/715


def stratified_split(df: pd.DataFrame, seed: int = 42) -> dict[str, str]:
    """Assign each image to a split, stratified by its rarest class (keeps rare classes in val/test)."""
    freq = df["class"].value_counts()
    key = df.groupby("file_name")["class"].agg(lambda s: min(set(s), key=lambda c: freq[c]))
    rng = np.random.default_rng(seed)
    out = {}
    for _, files in key.groupby(key):
        f = files.index.to_numpy().copy()
        rng.shuffle(f)
        n_val = round(len(f) * SPLIT_FRAC["val"])
        n_test = round(len(f) * SPLIT_FRAC["test"])
        for i, name in enumerate(f):
            out[name] = "val" if i < n_val else "test" if i < n_val + n_test else "train"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(RAW / "ExDark.zip"))
    ap.add_argument("--force", action="store_true", help="overwrite an existing dataset (loses label edits)")
    a = ap.parse_args()

    if (YOLO / "labels" / "train").exists() and not a.force:
        raise SystemExit(f"{YOLO} already exists; pass --force to rebuild (this discards label edits).")
    if YOLO.exists():
        shutil.rmtree(YOLO)

    src = Path(a.zip)
    if src.is_dir():  # unzipped copy, e.g. a dataset mounted under /kaggle/input
        meta = next(src.rglob("metadata.csv"))
        df = pd.read_csv(meta)
        images = [str(q) for q in meta.parent.iterdir()
                  if q.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]
        read = lambda m: Path(m).read_bytes()
    else:
        z = zipfile.ZipFile(src)
        df = pd.read_csv(io.BytesIO(z.read("ExDark/metadata.csv")))
        images = [n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
        read = z.read
    df = df[df["class"].isin(CLASSES)]
    split_of = stratified_split(df)
    stats = Counter()

    for n, member in enumerate(images):
        fname = member.replace("\\", "/").split("/")[-1]
        stem = fname.rsplit(".", 1)[0]
        split = split_of.get(fname, "train")  # images without boxes go to train as background
        rows = df[df.file_name == fname]

        im = Image.open(io.BytesIO(read(member)))
        raw_w, raw_h = im.size
        orient = im.getexif().get(0x0112, 1)
        ann_w, ann_h = (int(rows.img_w.iloc[0]), int(rows.img_h.iloc[0])) if len(rows) else (raw_w, raw_h)

        if orient != 1:
            t = ImageOps.exif_transpose(im)
            im = t if t.size == (ann_w, ann_h) and t.size != (raw_w, raw_h) else im
            stats["exif_fixed"] += 1
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        w, h = im.size
        if (w, h) != (ann_w, ann_h):
            stats["size_mismatch_rescaled"] += 1

        out_img = YOLO / "images" / split / f"{stem}.jpg"
        out_img.parent.mkdir(parents=True, exist_ok=True)
        im.convert("RGB").save(out_img, quality=95)  # uniform .jpg, EXIF stripped

        boxes = []
        for r in rows.itertuples():
            x0, y0 = max(r.x, 0) / ann_w, max(r.y, 0) / ann_h
            x1, y1 = min(r.x + r.w, ann_w) / ann_w, min(r.y + r.h, ann_h) / ann_h
            if x1 - x0 < 1e-3 or y1 - y0 < 1e-3:
                stats["degenerate_dropped"] += 1
                continue
            boxes.append([CLASSES.index(r._2), (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0])
        write_labels(YOLO / "labels" / split / f"{stem}.txt",
                     np.array(boxes, dtype=np.float32).reshape(-1, 5))
        stats[split] += 1
        if n % 500 == 0:
            print(f"{n}/{len(images)}", flush=True)

    DATASET_YAML.write_text(
        f"path: {YOLO.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"nc: {len(CLASSES)}\nnames: {json.dumps(CLASSES)}\n")
    print("done:", dict(stats))


if __name__ == "__main__":
    main()
