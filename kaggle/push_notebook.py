"""Upload kaggle/lowlight_solution.ipynb to Kaggle as a notebook (private by default).

Needs a Kaggle API token in ~/.kaggle/kaggle.json (Kaggle > Settings > API > Create New Token).
Pushing also starts a run of the notebook on Kaggle.

Run: python kaggle/push_notebook.py [--public]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TITLE = "Low-light detection: fixing labels"
SLUG = "low-light-detection-fixing-labels"
COMPETITION = "the-3lc-low-light-detection-challenge"


def kaggle_username() -> str:
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    cfg = Path.home() / ".kaggle" / "kaggle.json"
    if not cfg.exists():
        sys.exit(f"No Kaggle token found at {cfg}. Create one under Kaggle > Settings > API.")
    return json.loads(cfg.read_text())["username"]  # only the username is read here


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", action="store_true", help="publish publicly instead of privately")
    a = ap.parse_args()

    meta = {
        "id": f"{kaggle_username()}/{SLUG}",
        "title": TITLE,
        "code_file": "lowlight_solution.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": not a.public,
        "enable_gpu": True,
        "enable_internet": True,
        "competition_sources": [COMPETITION],
        "dataset_sources": [],
        "kernel_sources": [],
    }
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(HERE / "lowlight_solution.ipynb", tmp)
        (Path(tmp) / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        kaggle = Path(sys.executable).with_name("kaggle")
        subprocess.run([str(kaggle), "kernels", "push", "-p", tmp], check=True)


if __name__ == "__main__":
    main()
