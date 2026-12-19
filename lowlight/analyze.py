"""Mine likely label errors by comparing a trained model's predictions with the labels.

Run: python -m lowlight.analyze --run baseline --split train

Candidate types (all need human review in the UI before they change a label):
  missing     confident prediction that overlaps no label at all       -> add box
  wrong_class prediction overlaps a label of another class (IoU>=.5)  -> relabel
  loose_box   same class, but box extents disagree (.2<=IoU<.6)        -> replace box
  spurious    label that no prediction of any class touches            -> delete box
"""
from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from .config import ANALYSIS, CLASSES, IMGSZ, RUNS, YOLO
from .labels import iou_matrix, read_labels


def cand_id(*parts) -> str:
    return hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:12]


def analyze_image(split, stem, gt, pred, conf_missing=0.5, conf_class=0.5, conf_loose=0.5):
    """gt: (N,5) cls,xywhn   pred: (M,6) cls,conf,xywhn"""
    rows = []
    iou = iou_matrix(pred[:, 2:6], gt[:, 1:5])  # (M, N)
    for j, p in enumerate(pred):
        pc, conf, box = int(p[0]), float(p[1]), p[2:6].round(5).tolist()
        best_any = float(iou[j].max()) if gt.size else 0.0
        same = gt[:, 0] == pc if gt.size else np.zeros(0, bool)
        best_same = float(iou[j][same].max()) if same.any() else 0.0
        if conf >= conf_missing and best_any < 0.1:
            rows.append(dict(type="missing", cls=pc, conf=conf, box=box, gt_cls=None, gt_box=None, iou=best_any))
        elif conf >= conf_class and best_any >= 0.5 and best_same < 0.5:
            k = int(iou[j].argmax())
            rows.append(dict(type="wrong_class", cls=pc, conf=conf, box=box, gt_cls=int(gt[k, 0]),
                             gt_box=gt[k, 1:5].round(5).tolist(), iou=best_any))
        elif conf >= conf_loose and 0.2 <= best_same < 0.6:
            k = int(np.where(same)[0][iou[j][same].argmax()])
            rows.append(dict(type="loose_box", cls=pc, conf=conf, box=box, gt_cls=int(gt[k, 0]),
                             gt_box=gt[k, 1:5].round(5).tolist(), iou=best_same))
    for k, g in enumerate(gt):  # labels nothing predicted near
        touched = float(iou[:, k].max()) if len(pred) else 0.0
        if touched < 0.1:
            rows.append(dict(type="spurious", cls=int(g[0]), conf=0.0, box=None, gt_cls=int(g[0]),
                             gt_box=g[1:5].round(5).tolist(), iou=touched))
    for r in rows:
        r.update(split=split, image=stem, cls_name=CLASSES[r["cls"]] if r["cls"] < len(CLASSES) else str(r["cls"]))
        r["id"] = cand_id(split, stem, r["type"], r["box"], r["gt_box"])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--conf-missing", type=float, default=0.5, help="min confidence for 'missing' candidates")
    ap.add_argument("--out-name", default=None, help="analysis subfolder (default: the run name)")
    a = ap.parse_args()

    from ultralytics import YOLO as Model

    weights = RUNS / a.run / "weights" / "best.pt"
    model = Model(str(weights))
    img_dir = YOLO / "images" / a.split
    files = sorted(img_dir.glob("*.jpg"))
    all_rows, per_image = [], []
    for i in range(0, len(files), a.batch):
        chunk = files[i:i + a.batch]
        for f, res in zip(chunk, model.predict([str(p) for p in chunk], imgsz=IMGSZ, conf=0.05,
                                                verbose=False, half=True)):
            b = res.boxes
            pred = np.concatenate([b.cls.cpu().numpy()[:, None], b.conf.cpu().numpy()[:, None],
                                   b.xywhn.cpu().numpy()], axis=1) if len(b) else np.zeros((0, 6))
            gt = read_labels(YOLO / "labels" / a.split / f"{f.stem}.txt")
            rows = analyze_image(a.split, f.stem, gt, pred, conf_missing=a.conf_missing)
            all_rows += rows
            per_image.append(dict(image=f.stem, n_gt=len(gt), n_pred50=int((pred[:, 1] >= .5).sum()),
                                  n_cand=len(rows)))
        print(f"{min(i + a.batch, len(files))}/{len(files)}", flush=True)

    out = ANALYSIS / (a.out_name or a.run)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_json(out / f"candidates_{a.split}.json", orient="records")
    pd.DataFrame(per_image).to_csv(out / f"images_{a.split}.csv", index=False)
    print(json.dumps(pd.DataFrame(all_rows)["type"].value_counts().to_dict() if all_rows else {}))


if __name__ == "__main__":
    main()
