"""Render candidates as a grid of brightened crops for fast visual review.

python -m lowlight.contact_sheet --run baseline_e60 --type missing --min-conf 0.6 --n 48 --out sheet.jpg
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .config import ANALYSIS, CLASSES, image_path

TILE = 256


def tile(row, gamma: float = 2.2) -> Image.Image:
    im = Image.open(image_path(row.split, row.image)).convert("RGB")
    a = np.asarray(im, dtype=np.float32) / 255
    im = Image.fromarray((np.power(a, 1 / gamma) * 255).astype(np.uint8))
    W, H = im.size
    boxes = []
    if isinstance(row.box, list):
        boxes.append((row.box, "#ffd600"))
    if isinstance(row.gt_box, list):
        boxes.append((row.gt_box, "#ff1744"))
    xs = [(b[0] - b[2] / 2) * W for b, _ in boxes] + [(b[0] + b[2] / 2) * W for b, _ in boxes]
    ys = [(b[1] - b[3] / 2) * H for b, _ in boxes] + [(b[1] + b[3] / 2) * H for b, _ in boxes]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    side = max(max(xs) - min(xs), max(ys) - min(ys)) * 1.8 + 40
    x0, y0 = cx - side / 2, cy - side / 2
    d = ImageDraw.Draw(im)
    for (xc, yc, w, h), col in boxes:
        d.rectangle([(xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H],
                    outline=col, width=max(2, int(side / 90)))
    t = im.crop((int(x0), int(y0), int(x0 + side), int(y0 + side))).resize((TILE, TILE))
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--type", default="missing")
    ap.add_argument("--min-conf", type=float, default=0.6)
    ap.add_argument("--max-conf", type=float, default=1.01)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    d = pd.read_json(ANALYSIS / a.run / f"candidates_{a.split}.json", dtype={"image": str, "id": str})
    d = d[(d.type == a.type) & (d.conf >= a.min_conf) & (d.conf < a.max_conf)].sort_values("conf", ascending=False)
    d = d.iloc[a.offset:a.offset + a.n]
    rows = (len(d) + a.cols - 1) // a.cols
    sheet = Image.new("RGB", (a.cols * TILE, rows * (TILE + 22)), "white")
    dr = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("arialbd.ttf", 14)
    for i, r in enumerate(d.itertuples()):
        x, y = (i % a.cols) * TILE, (i // a.cols) * (TILE + 22)
        sheet.paste(tile(r), (x, y + 22))
        gt = f" (lbl {CLASSES[int(r.gt_cls)]})" if a.type in ("wrong_class",) else ""
        dr.text((x + 3, y + 3), f"#{i + a.offset} {r.cls_name} {r.conf:.2f}{gt}", fill="black", font=font)
    sheet.save(a.out, quality=88)
    d.assign(idx=range(a.offset, a.offset + len(d)))[["idx", "id", "image", "cls_name", "conf"]].to_csv(
        a.out.rsplit(".", 1)[0] + ".csv", index=False)
    print(a.out, len(d))


if __name__ == "__main__":
    main()
