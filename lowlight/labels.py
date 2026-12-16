"""Read/write YOLO label files, apply reviewed edits, and manage label revisions."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

from .config import EDIT_LOG, REVISIONS, YOLO, label_path


def read_labels(path: Path) -> np.ndarray:
    """Return an (N, 5) array: cls, xc, yc, w, h (normalized)."""
    if not path.exists():
        return np.zeros((0, 5), dtype=np.float32)
    rows = [l.split() for l in path.read_text().splitlines() if l.strip()]
    if not rows:
        return np.zeros((0, 5), dtype=np.float32)
    return np.array([[float(v) for v in r[:5]] for r in rows], dtype=np.float32)


def write_labels(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{int(r[0])} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f}" for r in arr]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def xywh2xyxy(b: np.ndarray) -> np.ndarray:
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    return np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                     b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], axis=1)


def iou_matrix(a_xywh: np.ndarray, b_xywh: np.ndarray) -> np.ndarray:
    a, b = xywh2xyxy(a_xywh), xywh2xyxy(b_xywh)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def _find_gt(arr: np.ndarray, gt_box: list[float]) -> int | None:
    """Locate a GT row by geometry (robust to earlier edits shifting indices)."""
    if len(arr) == 0:
        return None
    ious = iou_matrix(np.array([gt_box]), arr[:, 1:5])[0]
    i = int(np.argmax(ious))
    return i if ious[i] > 0.95 else None


def apply_edit(split: str, image: str, action: str, cls: int | None = None,
               box: list[float] | None = None, gt_box: list[float] | None = None,
               source: str = "review") -> str:
    """Apply one human-reviewed edit to a label file.

    action: add | relabel | replace_box | delete
    """
    p = label_path(split, image)
    arr = read_labels(p)
    if action == "add":
        arr = np.vstack([arr, [[cls, *box]]]) if len(arr) else np.array([[cls, *box]], dtype=np.float32)
    else:
        i = _find_gt(arr, gt_box)
        if i is None:
            return "GT box not found (already edited?)"
        if action == "relabel":
            arr[i, 0] = cls
        elif action == "replace_box":
            arr[i, 1:5] = box
        elif action == "delete":
            arr = np.delete(arr, i, axis=0)
        else:
            raise ValueError(action)
    write_labels(p, arr)
    with EDIT_LOG.open("a") as f:
        f.write(json.dumps({"t": time.time(), "split": split, "image": image, "action": action,
                            "cls": cls, "box": box, "gt_box": gt_box, "source": source}) + "\n")
    _clear_cache(split)
    return "ok"


def _clear_cache(split: str) -> None:
    c = YOLO / "labels" / f"{split}.cache"
    if c.exists():
        c.unlink()


# ---------------------------------------------------------------- revisions
def list_revisions() -> list[dict]:
    REVISIONS.mkdir(parents=True, exist_ok=True)
    out = []
    for d in sorted(REVISIONS.iterdir()):
        meta = d / "meta.json"
        if meta.exists():
            out.append(json.loads(meta.read_text()) | {"path": str(d)})
    return out


def commit_revision(name: str, note: str = "") -> str:
    """Snapshot the current train+val labels under a descriptive name."""
    REVISIONS.mkdir(parents=True, exist_ok=True)
    slug = time.strftime("%Y%m%d-%H%M%S") + "_" + "".join(c if c.isalnum() or c in "-_" else "-" for c in name)
    dst = REVISIONS / slug
    for split in ("train", "val"):
        shutil.copytree(YOLO / "labels" / split, dst / split,
                        ignore=shutil.ignore_patterns("*.cache"))
    n_edits = sum(1 for _ in EDIT_LOG.open()) if EDIT_LOG.exists() else 0
    n_boxes = sum(len(read_labels(p)) for p in (dst / "train").glob("*.txt"))
    (dst / "meta.json").write_text(json.dumps({"name": slug, "note": note, "time": time.time(),
                                               "edits_so_far": n_edits, "train_boxes": n_boxes}, indent=2))
    return slug


def restore_revision(slug: str) -> None:
    """Copy the snapshot next to the live labels first, then swap folders (never half-restored).

    Only train labels are restored: val/test are the cleaned benchmark and stay fixed
    (originals are kept in data/eval_labels_original).
    """
    src = REVISIONS / slug
    for split in ("train",):
        dst = YOLO / "labels" / split
        tmp, old = dst.with_name(split + ".restoring"), dst.with_name(split + ".old")
        for d in (tmp, old):
            if d.exists():
                shutil.rmtree(d)
        shutil.copytree(src / split, tmp)
        dst.rename(old)
        tmp.rename(dst)
        shutil.rmtree(old)
        _clear_cache(split)
    with EDIT_LOG.open("a") as f:
        f.write(json.dumps({"t": time.time(), "split": "*", "image": "*", "action": "restore",
                            "cls": None, "box": None, "gt_box": None, "source": slug}) + "\n")
