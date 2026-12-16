"""Shared paths and constants for the low-light detection project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
YOLO = DATA / "yolo"                 # images/{train,val,test}, labels/{train,val,test}
REVISIONS = DATA / "revisions"       # snapshots of the training labels
EDIT_LOG = DATA / "edits.jsonl"      # every label edit made in the review UI
RUNS = ROOT / "runs"                 # training runs
ANALYSIS = ROOT / "analysis"         # label-error candidates per run
SUBMISSIONS = ROOT / "submissions"
DATASET_YAML = YOLO / "dataset.yaml"

# Class order matches the competition's dataset.yaml (ids 0-11).
CLASSES = ["Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat",
           "Chair", "Cup", "Dog", "Motorbike", "People", "Table"]
SPLITS = ("train", "val", "test")
BASE_WEIGHTS = "yolo11n.pt"
IMGSZ = 640
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def label_path(split: str, image_stem: str) -> Path:
    return YOLO / "labels" / split / f"{image_stem}.txt"


def image_path(split: str, image_stem: str) -> Path:
    d = YOLO / "images" / split
    for p in d.glob(f"{image_stem}.*"):
        return p
    raise FileNotFoundError(f"{split}/{image_stem}")
