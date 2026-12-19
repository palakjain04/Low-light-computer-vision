# Low-Light Detection Studio

## The problem

Detect 12 kinds of objects (Bicycle, Boat, Bottle, Bus, Car, Cat, Chair, Cup, Dog, Motorbike, People,
Table) in photos taken at night or in very dim light, scored by **mAP@0.5**. The setup is modeled on the
Kaggle *3LC Low-Light Detection Challenge*: the model is fixed (**YOLOv11n, COCO-pretrained, 640 px**),
so you can't win with a bigger network. The lever is the **data**. The ExDark dataset (7,363 images)
has many label errors, because annotators miss objects in the dark and sometimes pick the wrong class.
This project finds those errors, fixes them after a human check, retrains, and measures whether the
fixes helped.

## Architecture

```mermaid
flowchart LR
    A[Dataset] --> B[Train model]
    B --> C[Find suspect labels]
    C --> D[Review and fix labels]
    D -->|retrain| B
    B --> E[Evaluate on val/test]
```

Train a model, let it point at labels that look wrong, fix the real errors, and retrain. Each model
is scored on the same val/test sets to see whether the fixes helped.

## Quick start

```powershell
.\run_app.ps1          # opens the UI at http://localhost:8501
```

Everything below can be done from the UI. The same steps also run from the command line:

```powershell
.\.venv\Scripts\python -m lowlight.prepare                       # raw zip -> data/yolo (once)
.\.venv\Scripts\python -m lowlight.train --name baseline --epochs 30
.\.venv\Scripts\python -m lowlight.analyze --run baseline --split train
.\.venv\Scripts\python -m lowlight.predict --run baseline        # test mAP50 + submission CSV
```

## Kaggle notebook

`kaggle/lowlight_solution.ipynb` reproduces the solution on Kaggle: it converts an attached ExDark
dataset, replays every reviewed fix from `data/edits.jsonl` with `python -m lowlight.replay`, and scores
the shipped v3 model (or retrains it). Dataset images are not stored in this repository.

## UI pages

| Page | What it does |
|---|---|
| Overview | split sizes, boxes per class, all runs with their scores |
| Train | start a run (epochs, batch, lr, optimizer, brightness aug, mosaic, mixup…), live mAP / loss curves |
| Review labels | runs the error-mining analysis; review candidates in a fast **grid** (tick the real errors, the rest are rejected) or one at a time on the full brightened image |
| Revisions | commit the current labels under a descriptive name, restore an earlier revision, edit log |
| Evaluate & submit | test/val mAP50, per-class AP, compare runs, download a competition-format `submission.csv` |
| Try it | run any trained model on an uploaded image or browse the test set against ground truth |

Only one background job (train / analyze / evaluate) runs at a time; its progress is shown in the sidebar.

## Label-error types mined by `lowlight.analyze`

| Type | Rule | Fix applied when you accept |
|---|---|---|
| **missing** | prediction conf ≥ 0.5 that overlaps no label (IoU < 0.1) | add the box |
| **wrong_class** | prediction overlaps a label of another class (IoU ≥ 0.5) | relabel |
| **loose_box** | same class but 0.2 ≤ IoU < 0.6 | replace with the model's box |
| **spurious** | label that no prediction touches | delete (or relabel) |

Start with **missing** at high confidence: in the dark, annotators miss many objects, so fixing these
has the biggest payoff. Then lower the threshold step by step. Judge every candidate against the
labeling rules: a Chair needs a backrest, a minivan is a Car, a soda can is not a Bottle, and statues
or mannequins are not People.

**Evaluate on the test split only after you've committed a revision.** Use val to choose between
experiments, so the test score stays an honest held-out number. Don't fix val/test labels using
test-set predictions.

**Val and test are a fixed, cleaned benchmark.** Their original ExDark labels had the same errors
as train (missed objects, people labeled Table), which penalised models trained on fixed labels.
Version `clean-v1` (66 edits, source `eval-clean-v1` in `data/edits.jsonl`) was made by mining
suspects with `baseline_e60` (the model trained on the *original* labels, so any bias favours the
baseline) and checking each one by eye against the rules above. Copies:
`data/eval_labels_original/` and `data/eval_labels_clean_v1/`. Restoring a revision only restores
**train** labels, so the benchmark never changes under you. Every model must be re-scored after any
benchmark change.

## Results

YOLOv11n, 640 px, 60 epochs. mAP@0.5 on the cleaned val/test benchmark, averaged over 2 seeds
(seed 0 and seed 1).

| Train labels | Val mAP50 | Test mAP50 |
|---|---|---|
| Original ExDark | 0.730 | 0.762 |
| fixes-v1 (missing + class fixes) | 0.734 | 0.757 |
| fixes-v2 (v1 + 134 missing boxes + 8 Table relabels) | 0.731 | 0.767 |
| fixes-v3 (v2 + 23 tighter boxes + 209 missing boxes) | 0.734 | 0.766 |

Training the same setup with a different seed changes the score by about 0.5 to 1 point. All four label
versions fall within that range, so the train-label fixes have not yet given a gain that rises above
seed noise. v3 is the most consistent: it ties the best val score and is within 0.1 point of the best test
score, and its two seeds agree closely. Cleaning the val/test labels did matter: it raised every model's
measured score by about 0.8 points.

## Layout

```
app.py                 Streamlit UI
lowlight/config.py     paths, class list
lowlight/prepare.py    ExDark zip -> YOLO (EXIF-safe, stratified 80/10/10 split)
lowlight/train.py      YOLOv11n training
lowlight/analyze.py    label-error mining
lowlight/labels.py     label I/O, reviewed edits, revisions
lowlight/predict.py    evaluation + submission CSV
lowlight/jobs.py       background job runner
data/yolo/             images + labels (labels are edited in place)
data/revisions/        label snapshots (restore = train labels only)
data/eval_labels_*/    original and cleaned val/test labels
runs/<name>/           weights, results.csv, eval_*.json
```

Dataset: ExDark (Loh & Chan, 2019), BSD-3-Clause.
