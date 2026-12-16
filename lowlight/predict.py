"""Evaluate a run on the held-out test split and write a competition-format submission CSV.

Run: python -m lowlight.predict --run baseline
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from .config import DATASET_YAML, IMGSZ, RUNS, SUBMISSIONS, YOLO


def evaluate(run: str, split: str = "test") -> dict:
    from ultralytics import YOLO as Model

    model = Model(str(RUNS / run / "weights" / "best.pt"))
    m = model.val(data=str(DATASET_YAML), split=split, imgsz=IMGSZ, batch=8, workers=0, conf=0.001,
                  iou=0.7, max_det=100, plots=False, verbose=False,
                  project=str(RUNS / run), name=f"eval_{split}", exist_ok=True)
    names = model.names
    per_class = {names[c]: float(m.box.ap50[i]) for i, c in enumerate(m.box.ap_class_index)}
    res = {"run": run, "split": split, "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
           "precision": float(m.box.mp), "recall": float(m.box.mr), "per_class_AP50": per_class,
           "time": time.time()}
    (RUNS / run / f"eval_{split}.json").write_text(json.dumps(res, indent=2))
    return res


def make_submission(run: str, conf: float = 0.001) -> str:
    """id,image_id,prediction_string with 'cls conf xc yc w h' tuples (normalized), or 'no box'."""
    from ultralytics import YOLO as Model

    model = Model(str(RUNS / run / "weights" / "best.pt"))
    files = sorted((YOLO / "images" / "test").glob("*.jpg"))
    rows = []
    for i in range(0, len(files), 32):
        chunk = files[i:i + 32]
        for f, r in zip(chunk, model.predict([str(p) for p in chunk], imgsz=IMGSZ, conf=conf,
                                             max_det=100, verbose=False)):
            b = r.boxes
            parts = [f"{int(c)} {s:.4f} {x:.4f} {y:.4f} {w:.4f} {h:.4f}"
                     for c, s, (x, y, w, h) in zip(b.cls.tolist(), b.conf.tolist(), b.xywhn.tolist())
                     if int(c) <= 11]
            rows.append({"image_id": f.stem, "prediction_string": " ".join(parts) or "no box"})
    df = pd.DataFrame(rows).reset_index().rename(columns={"index": "id"})
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    out = SUBMISSIONS / f"submission_{run}_{time.strftime('%Y%m%d-%H%M%S')}.csv"
    df.to_csv(out, index=False)
    return str(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--no-submission", action="store_true")
    a = ap.parse_args()
    print(json.dumps(evaluate(a.run, a.split), indent=2))
    if not a.no_submission:
        print("submission:", make_submission(a.run))


if __name__ == "__main__":
    main()
