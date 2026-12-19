"""Rebuild the fixed labels by replaying the reviewed edits in data/edits.jsonl.

Start from labels made by `lowlight.prepare` (the original ExDark labels) and apply every
logged edit in order. The result is the final train labels (fixes-v3) and the cleaned
val/test benchmark (clean-v1). Restore entries in the log only mark experiments and are skipped.

Run: python -m lowlight.replay [--labels data/yolo/labels] [--log data/edits.jsonl]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .config import EDIT_LOG, YOLO
from .labels import _find_gt, read_labels, write_labels


def replay(labels_root: Path, log: Path, splits=("train", "val", "test")) -> Counter:
    stats = Counter()
    for line in log.read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e["action"] == "restore" or e["split"] not in splits:
            continue
        p = labels_root / e["split"] / f"{e['image']}.txt"
        arr = read_labels(p)
        if e["action"] == "add":
            row = np.array([[e["cls"], *e["box"]]], dtype=np.float32)
            arr = np.vstack([arr, row]) if len(arr) else row
        else:
            i = _find_gt(arr, e["gt_box"])
            if i is None:
                stats["not_found"] += 1
                continue
            if e["action"] == "relabel":
                arr[i, 0] = e["cls"]
            elif e["action"] == "replace_box":
                arr[i, 1:5] = e["box"]
            elif e["action"] == "delete":
                arr = np.delete(arr, i, axis=0)
        write_labels(p, arr)
        stats[f"{e['split']}:{e['action']}"] += 1
    for split in splits:
        cache = labels_root / f"{split}.cache"
        if cache.exists():
            cache.unlink()
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(YOLO / "labels"))
    ap.add_argument("--log", default=str(EDIT_LOG))
    a = ap.parse_args()
    print(dict(replay(Path(a.labels), Path(a.log))))


if __name__ == "__main__":
    main()
