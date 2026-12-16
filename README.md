# 🌙 Low-Light Detection Studio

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
flowchart TD
    subgraph DATA["1 · Data"]
        ZIP[("ExDark zip<br/>images + metadata.csv")]
        PREP["prepare.py<br/>convert to YOLO format<br/>EXIF fix, 80/10/10 split"]
        LBL[("data/yolo<br/>images + label .txt files")]
        ZIP --> PREP --> LBL
    end

    subgraph LOOP["2 · Data-centric loop (repeat)"]
        TRAIN["train.py<br/>YOLOv11n, 640 px, seed"]
        RUNS[("runs/&lt;name&gt;<br/>weights, results.csv")]
        MINE["analyze.py<br/>mine suspect labels:<br/>missing · wrong_class<br/>loose_box · spurious"]
        REVIEW["Review in UI<br/>contact_sheet.py grid<br/>human accepts or rejects"]
        EDIT["labels.py<br/>apply_edit → edits.jsonl"]
        REV[("data/revisions<br/>train label snapshots")]
        TRAIN --> RUNS --> MINE --> REVIEW --> EDIT --> REV
        REV -- "retrain on fixed labels" --> TRAIN
    end

    subgraph EVAL["3 · Measure"]
        BENCH[("Cleaned val/test<br/>fixed benchmark")]
        PRED["predict.py<br/>mAP50 per class"]
        CMP["Compare runs<br/>2 seeds each = noise check"]
        SUB[/"submission.csv"/]
        BENCH --> PRED --> CMP
        PRED --> SUB
    end

    LBL --> TRAIN
    RUNS --> PRED

    subgraph UI["Streamlit app (app.py) drives every step"]
        JOBS["jobs.py<br/>one background job at a time,<br/>live progress + logs"]
    end
    JOBS -.-> TRAIN
    JOBS -.-> MINE
    JOBS -.-> PRED
```

**In words:** the raw dataset is converted once. Then the loop runs: train a model, let it point at
labels that look wrong, check those suspects by eye, apply the accepted fixes, snapshot the labels,
and retrain. Every model is scored on the same cleaned val/test sets, and each setup is trained with
two random seeds so that a real gain can be told apart from run-to-run noise.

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

## UI pages

| Page | What it does |
|---|---|
| 🏠 Overview | split sizes, boxes per class, all runs with their scores |
| 🏋️ Train | start a run (epochs, batch, lr, optimizer, brightness aug, mosaic, mixup…), live mAP / loss curves |
| 🔍 Review labels | runs the error-mining analysis; review candidates in a fast **grid** (tick the real errors, the rest are rejected) or one at a time on the full brightened image |
| 🗂 Revisions | commit the current labels under a descriptive name, restore an earlier revision, edit log |
| 📊 Evaluate & submit | test/val mAP50, per-class AP, compare runs, download a competition-format `submission.csv` |
| 🖼 Try it | run any trained model on an uploaded image or browse the test set against ground truth |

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
