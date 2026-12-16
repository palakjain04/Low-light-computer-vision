"""Train YOLOv11n on the current labels. Run: python -m lowlight.train --name baseline --epochs 30"""
from __future__ import annotations

import argparse
import hashlib
import json
import time

from .config import BASE_WEIGHTS, DATASET_YAML, IMGSZ, RUNS, YOLO


def labels_fingerprint() -> str:
    h = hashlib.sha1()
    for split in ("train", "val"):
        for p in sorted((YOLO / "labels" / split).glob("*.txt")):
            h.update(p.name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--optimizer", default="auto")
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hsv_v", type=float, default=0.4, help="brightness augmentation")
    ap.add_argument("--mosaic", type=float, default=1.0)
    ap.add_argument("--mixup", type=float, default=0.0)
    ap.add_argument("--cos_lr", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="change to measure run-to-run noise")
    a = ap.parse_args()

    from ultralytics import YOLO as Model
    from ultralytics.engine.trainer import BaseTrainer

    # On Windows a checkpoint file can be briefly locked (e.g. by a virus scanner), which made
    # torch.save fail with "OSError: [Errno 22]" and killed a run at epoch 42. Retry instead.
    _save = BaseTrainer.save_model

    def save_with_retry(self, *args, **kw):
        for attempt in range(5):
            try:
                return _save(self, *args, **kw)
            except OSError as e:
                print(f"checkpoint save failed ({e}), retry {attempt + 1}/5", flush=True)
                time.sleep(5)
        return _save(self, *args, **kw)

    BaseTrainer.save_model = save_with_retry

    for split in ("train", "val", "test"):  # labels may have changed since last run
        c = YOLO / "labels" / f"{split}.cache"
        if c.exists():
            c.unlink()

    run_dir = RUNS / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = vars(a) | {"model": BASE_WEIGHTS, "imgsz": IMGSZ, "labels_fp": labels_fingerprint(),
                      "started": time.time(), "status": "running"}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    model = Model(BASE_WEIGHTS)
    try:
        model.train(data=str(DATASET_YAML), imgsz=IMGSZ, epochs=a.epochs, batch=a.batch,
                    lr0=a.lr0, optimizer=a.optimizer, patience=a.patience, workers=a.workers,
                    hsv_v=a.hsv_v, mosaic=a.mosaic, mixup=a.mixup, cos_lr=a.cos_lr,
                    project=str(RUNS), name=a.name, exist_ok=True, seed=a.seed, plots=True,
                    verbose=True)
        meta["status"] = "done"
    except Exception as e:  # noqa: BLE001
        meta["status"] = f"failed: {e}"
        raise
    finally:
        meta["finished"] = time.time()
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
