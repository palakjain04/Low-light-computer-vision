"""Low-Light Detection Studio — run with:  streamlit run app.py"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

from lowlight import jobs
from lowlight.config import (ANALYSIS, CLASSES, EDIT_LOG, RAW, RUNS, SUBMISSIONS, YOLO, image_path,
                             label_path)
from lowlight.labels import apply_edit, commit_revision, list_revisions, read_labels, restore_revision

st.set_page_config(page_title="Low-Light Detection Studio", page_icon="🌙", layout="wide")

PALETTE = ["#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4",
           "#42d4f4", "#f032e6", "#bfef45", "#fabed4", "#469990", "#dcbeff"]
REVIEWS = ANALYSIS / "reviews.json"


# ------------------------------------------------------------------ helpers
def brighten(im: Image.Image, gamma: float) -> Image.Image:
    if gamma == 1.0:
        return im
    a = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return Image.fromarray((np.power(a, 1.0 / gamma) * 255).clip(0, 255).astype(np.uint8))


def draw(im: Image.Image, boxes: list[tuple], width: int = 3) -> Image.Image:
    """boxes: (xywhn, color, text, dashed)"""
    im = im.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    W, H = im.size
    lw = max(2, int(width * max(W, H) / 800))
    try:
        font = ImageFont.truetype("arialbd.ttf", max(16, int(26 * max(W, H) / 800)))
    except OSError:
        font = ImageFont.load_default()
    for (xc, yc, w, h), color, text in boxes:
        x0, y0, x1, y1 = (xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H
        d.rectangle([x0, y0, x1, y1], outline=color, width=lw)
        if text:
            tb = d.textbbox((x0, y0), text, font=font)
            ty = y0 - (tb[3] - tb[1]) - 4 if y0 > 24 else y0
            d.rectangle([x0, ty, x0 + tb[2] - tb[0] + 6, ty + tb[3] - tb[1] + 4], fill=color)
            d.text((x0 + 3, ty), text, fill="black", font=font)
    return im


def runs() -> list[str]:
    if not RUNS.exists():
        return []
    return sorted([p.name for p in RUNS.iterdir() if (p / "weights" / "best.pt").exists()],
                  key=lambda n: (RUNS / n).stat().st_mtime, reverse=True)


def run_summary(name: str) -> dict:
    d = RUNS / name
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    row = {"run": name, "epochs": meta.get("epochs"), "labels": meta.get("labels_fp"), "status": meta.get("status")}
    if (d / "results.csv").exists():
        r = pd.read_csv(d / "results.csv")
        r.columns = [c.strip() for c in r.columns]
        row["val mAP50 (best)"] = round(r["metrics/mAP50(B)"].max(), 4)
        row["epochs done"] = len(r)
    for split in ("val", "test"):
        f = d / f"eval_{split}.json"
        if f.exists():
            row[f"{split} mAP50 (eval)"] = round(json.loads(f.read_text())["mAP50"], 4)
    return row


def load_reviews() -> dict:
    return json.loads(REVIEWS.read_text()) if REVIEWS.exists() else {}


def save_review(cid: str, decision: str) -> None:
    r = load_reviews()
    r[cid] = {"decision": decision, "t": time.time()}
    REVIEWS.parent.mkdir(parents=True, exist_ok=True)
    REVIEWS.write_text(json.dumps(r))


def local_time(t: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))


@st.cache_data(show_spinner="Reading labels…")
def label_stats(n_edits: int, labels_mtime: float):
    """Class ids of every box per split. Cache key changes whenever labels are edited/restored."""
    counts, stats = {}, {}
    for split in ("train", "val", "test"):
        text = []
        files = list((YOLO / "labels" / split).glob("*.txt"))
        for f in files:
            text += [l.split(" ", 1)[0] for l in f.read_text().splitlines() if l.strip()]
        counts[split], stats[split] = len(files), np.array(text, dtype=int)
    return counts, stats


def dataset_ready() -> bool:
    return (YOLO / "dataset.yaml").exists()


# ------------------------------------------------------------------ job panel (sidebar)
@st.fragment(run_every=3)
def job_panel():
    cur = jobs.current()
    if not cur:
        st.caption("No jobs yet.")
        return
    if cur["alive"]:
        m, s = divmod(int(time.time() - cur["started"]), 60)
        st.info(f"⏳ **Running:** {cur['label']}  \n{m}m {s:02d}s elapsed")
        prog = jobs.progress(cur)
        if prog:
            st.caption(prog[:160])
        if st.button("⏹ Stop job", use_container_width=True):
            jobs.stop()
            st.rerun()
    elif cur["returncode"] == 0:
        st.success(f"✅ Finished: {cur['label']}")
    else:
        st.error(f"❌ Failed/stopped: {cur['label']}")


@st.fragment(run_every=5)
def job_log():
    cur = jobs.current()
    if cur:
        with st.expander(f"📜 Job log — {cur['label']}", expanded=False):
            st.code(jobs.log_tail(cur, 40) or "(no output yet)", language=None)


def launch(module: str, args: list[str], label: str):
    try:
        jobs.start(module, args, label)
        st.toast(f"Started: {label}")
        time.sleep(0.5)
        st.rerun()
    except RuntimeError as e:
        st.error(str(e))


# ------------------------------------------------------------------ pages
def page_overview():
    st.title("🌙 Low-Light Detection Studio")
    st.caption("Fixed model (YOLOv11n @ 640). The lever is label quality: train → find label errors → "
               "fix → retrain → compare.")
    if not dataset_ready():
        st.warning("Dataset not prepared yet.")
        zip_ok = (RAW / "ExDark.zip").exists()
        st.write(f"Raw zip: `{RAW / 'ExDark.zip'}` — {'found ✅' if zip_ok else 'missing ❌'}")
        if zip_ok and st.button("Prepare dataset (convert to YOLO + split)", type="primary"):
            launch("lowlight.prepare", [], "Prepare dataset")
        return

    cols = st.columns(4)
    n_edits = sum(1 for _ in EDIT_LOG.open()) if EDIT_LOG.exists() else 0
    counts, stats = label_stats(n_edits, (YOLO / "labels" / "train").stat().st_mtime)
    for i, split in enumerate(("train", "val", "test")):
        cols[i].metric(f"{split} images", counts[split], f"{len(stats[split])} boxes", delta_color="off")
    cols[3].metric("label edits", n_edits, f"{len(list_revisions())} revisions", delta_color="off")

    df = pd.DataFrame({s: np.bincount(v, minlength=len(CLASSES))[:len(CLASSES)] for s, v in stats.items()},
                      index=CLASSES)
    c1, c2 = st.columns([3, 2])
    c1.subheader("Boxes per class")
    c1.bar_chart(df, stack=False, height=320)
    c2.subheader("Runs")
    rs = [run_summary(r) for r in runs()]
    if rs:
        c2.dataframe(pd.DataFrame(rs), hide_index=True, use_container_width=True)
    else:
        c2.info("No runs yet — go to **Train**.")


def page_train():
    st.title("🏋️ Train")
    if not dataset_ready():
        st.warning("Prepare the dataset first (Overview page).")
        return
    with st.form("train"):
        c = st.columns(4)
        name = c[0].text_input("Run name", f"run_{time.strftime('%m%d_%H%M')}")
        epochs = c[1].number_input("Epochs", 1, 300, 30)
        batch = c[2].number_input("Batch", 2, 64, 16)
        patience = c[3].number_input("Patience", 1, 100, 20)
        c = st.columns(4)
        lr0 = c[0].number_input("lr0", 0.0001, 0.1, 0.01, format="%.4f")
        optimizer = c[1].selectbox("Optimizer", ["auto", "SGD", "AdamW"])
        hsv_v = c[2].slider("Brightness aug (hsv_v)", 0.0, 0.9, 0.4)
        mixup = c[3].slider("Mixup", 0.0, 0.5, 0.0)
        c = st.columns(4)
        mosaic = c[0].slider("Mosaic", 0.0, 1.0, 1.0)
        cos_lr = c[1].checkbox("Cosine LR")
        workers = c[2].number_input("Dataloader workers", 0, 16, 4)
        st.caption("Model and image size are fixed: YOLOv11n (COCO-pretrained) at 640 px. "
                   "The run always trains on the **current** labels (including your edits).")
        if st.form_submit_button("🚀 Start training", type="primary"):
            if (RUNS / name).exists():
                st.error("A run with this name exists.")
            else:
                args = ["--name", name, "--epochs", str(epochs), "--batch", str(batch), "--lr0", str(lr0),
                        "--optimizer", optimizer, "--patience", str(patience), "--hsv_v", str(hsv_v),
                        "--mosaic", str(mosaic), "--mixup", str(mixup), "--workers", str(workers)]
                launch("lowlight.train", args + (["--cos_lr"] if cos_lr else []), f"Train {name}")

    st.subheader("Training curves")
    all_runs = [p.name for p in RUNS.iterdir() if (p / "results.csv").exists()] if RUNS.exists() else []
    if not all_runs:
        st.info("No runs yet.")
        return
    sel = st.multiselect("Runs", all_runs, default=all_runs[-3:])
    live(sel)


@st.fragment(run_every=10)
def live(sel):
    frames = []
    for r in sel:
        df = pd.read_csv(RUNS / r / "results.csv")
        df.columns = [c.strip() for c in df.columns]
        df["run"] = r
        frames.append(df)
    if not frames:
        return
    df = pd.concat(frames)
    c1, c2 = st.columns(2)
    c1.caption("val mAP50")
    c1.line_chart(df.pivot_table(index="epoch", columns="run", values="metrics/mAP50(B)"), height=280)
    c2.caption("train box loss")
    c2.line_chart(df.pivot_table(index="epoch", columns="run", values="train/box_loss"), height=280)


def page_review():
    st.title("🔍 Find & fix label errors")
    rl = runs()
    if not rl:
        st.warning("Train a run first.")
        return
    c = st.columns([2, 1, 1])
    run = c[0].selectbox("Model run used to find errors", rl)
    split = c[1].selectbox("Split to review", ["train", "val"])
    cand_file = ANALYSIS / run / f"candidates_{split}.json"
    c[2].write("")
    if c[2].button("🔬 Run analysis", use_container_width=True):
        launch("lowlight.analyze", ["--run", run, "--split", split], f"Analyze {split} with {run}")
    if not cand_file.exists():
        st.info("Run the analysis to generate candidates (takes ~1–2 min on GPU).")
        return

    cand = pd.read_json(cand_file, dtype={"image": str, "split": str, "id": str})
    if cand.empty:
        st.success("No candidates.")
        return
    reviews = load_reviews()
    cand["status"] = cand["id"].map(lambda i: reviews.get(i, {}).get("decision", "pending"))

    TYPES = {"missing": "Missing label (model sees an unlabeled object)",
             "wrong_class": "Wrong class (label class ≠ confident prediction)",
             "loose_box": "Loose / drifting box",
             "spurious": "Spurious label (nothing predicted there)"}
    f = st.columns([2, 2, 1, 1])
    ctype = f[0].selectbox("Error type", list(TYPES), format_func=lambda t: f"{TYPES[t]}  "
                           f"[{((cand.type == t) & (cand.status == 'pending')).sum()} pending]")
    cls_f = f[1].multiselect("Class filter", CLASSES)
    min_conf = f[2].slider("Min confidence", 0.0, 1.0, 0.7 if ctype != "spurious" else 0.0, 0.05)
    gamma = f[3].slider("View brightness γ", 1.0, 4.0, 2.2, 0.1)

    q = cand[(cand.type == ctype) & (cand.status == "pending") & (cand.conf >= min_conf)]
    if cls_f:
        q = q[q.cls_name.isin(cls_f)]
    q = q.sort_values("conf", ascending=False)
    done = cand[cand.status != "pending"]
    st.caption(f"{len(q)} to review · {len(done)} reviewed so far "
               f"({(done.status == 'accepted').sum()} accepted, {(done.status == 'rejected').sum()} rejected)")
    if q.empty:
        st.success("Nothing left for this filter. Lower the confidence threshold or pick another type.")
        return

    mode = st.radio("Review mode", ["Grid (fast, 24 at a time)", "One at a time (full image)"],
                    horizontal=True, label_visibility="collapsed")
    if mode.startswith("Grid"):
        review_grid(q, ctype, gamma)
        return

    r = q.iloc[0]
    left, right = st.columns([3, 1])
    try:
        im = Image.open(image_path(r.split, r.image))
    except FileNotFoundError:
        st.error(f"Image not found: {r.split}/{r.image}. Re-run the analysis.")
        return
    gt = read_labels(label_path(r.split, r.image))
    boxes = [(g[1:5], "#00e676", CLASSES[int(g[0])] if int(g[0]) < 12 else str(int(g[0]))) for g in gt]
    if r.gt_box is not None and isinstance(r.gt_box, list):
        boxes.append((r.gt_box, "#ff1744", f"LABEL: {CLASSES[int(r.gt_cls)]}"))
    if r.box is not None and isinstance(r.box, list):
        boxes.append((r.box, "#ffd600", f"MODEL: {r.cls_name} {r.conf:.2f}"))
    left.image(draw(brighten(im, gamma), boxes), use_container_width=True,
               caption=f"{r.split}/{r.image} — green: labels · red: label in question · yellow: model")

    with right:
        st.markdown(f"### {TYPES[ctype].split(' (')[0]}")
        st.write(f"Model: **{r.cls_name}** ({r.conf:.2f})" if ctype != "spurious" else
                 f"Label: **{CLASSES[int(r.gt_cls)]}**")
        if ctype in ("wrong_class", "loose_box"):
            st.write(f"Label: **{CLASSES[int(r.gt_cls)]}** · IoU {r.iou:.2f}")
        st.caption("Check against the labeling guidelines, e.g. Chair needs a backrest, "
                   "a minivan is a Car, a soda can is not a Bottle, and statues are not People.")
        if ctype in ("missing", "wrong_class"):
            new_cls = st.selectbox("Class to apply", CLASSES, index=int(r.cls), key=f"cls_{r.id}")
        else:
            new_cls = CLASSES[int(r.cls)]
        label = {"missing": "✅ Add this box", "wrong_class": "✅ Relabel",
                 "loose_box": "✅ Use model's box", "spurious": "🗑 Delete label"}[ctype]
        if st.button(label, type="primary", use_container_width=True):
            action = {"missing": "add", "wrong_class": "relabel", "loose_box": "replace_box",
                      "spurious": "delete"}[ctype]
            msg = apply_edit(r.split, r.image, action, cls=CLASSES.index(new_cls),
                             box=r.box if isinstance(r.box, list) else None,
                             gt_box=r.gt_box if isinstance(r.gt_box, list) else None)
            save_review(r.id, "accepted" if msg == "ok" else "stale")
            st.rerun()
        if ctype == "spurious":
            rc = st.selectbox("…or relabel it as", CLASSES, index=int(r.gt_cls), key=f"rl_{r.id}")
            if st.button("Relabel", use_container_width=True):
                apply_edit(r.split, r.image, "relabel", cls=CLASSES.index(rc), gt_box=r.gt_box)
                save_review(r.id, "accepted")
                st.rerun()
        if st.button("❌ Reject (label is fine)", use_container_width=True):
            save_review(r.id, "rejected")
            st.rerun()
        if st.button("⏭ Skip for now", use_container_width=True):
            save_review(r.id, "skipped")
            st.rerun()
        st.divider()
        st.caption("When a batch is done, commit it on the **Revisions** page, then retrain.")


ACTION_OF = {"missing": "add", "wrong_class": "relabel", "loose_box": "replace_box", "spurious": "delete"}


def review_grid(q: pd.DataFrame, ctype: str, gamma: float, n: int = 24, cols: int = 4):
    """Tick the candidates that are real errors; everything unticked on the page is rejected."""
    from lowlight.contact_sheet import tile
    page = q.head(n)
    hint = {"missing": "Tick = the yellow box is a real, unlabeled object → add it",
            "wrong_class": "Tick = the model's class (title) is right, the label (red) is wrong → relabel",
            "loose_box": "Tick = the yellow box fits the SAME object better than the red label → replace. "
                         "Careful: often yellow is a different, neighbouring object",
            "spurious": "Tick = the red label is not a real object → delete"}[ctype]
    st.info(hint)
    with st.form(f"grid_{ctype}_{page.index[0]}"):
        picks = {}
        grid = st.columns(cols)
        for i, r in enumerate(page.itertuples()):
            with grid[i % cols]:
                try:
                    st.image(tile(r, gamma), use_container_width=True)
                except FileNotFoundError:
                    continue
                lbl = f" ← {CLASSES[int(r.gt_cls)]}" if ctype == "wrong_class" else ""
                text = f"Delete {CLASSES[int(r.gt_cls)]}" if ctype == "spurious" else f"{r.cls_name} {r.conf:.2f}{lbl}"
                picks[r.id] = st.checkbox(text, key=f"pick_{r.id}")
        a, b = st.columns(2)
        apply_all = a.form_submit_button("✅ Apply ticked, reject the rest", type="primary", use_container_width=True)
        skip = b.form_submit_button("⏭ Skip this page", use_container_width=True)
    if apply_all or skip:
        n_ok = 0
        for r in page.itertuples():
            if r.id not in picks:
                continue
            if skip:
                save_review(r.id, "skipped")
            elif picks[r.id]:
                msg = apply_edit(r.split, r.image, ACTION_OF[ctype], cls=int(r.cls),
                                 box=r.box if isinstance(r.box, list) else None,
                                 gt_box=r.gt_box if isinstance(r.gt_box, list) else None, source="grid-review")
                save_review(r.id, "accepted" if msg == "ok" else "stale")
                n_ok += msg == "ok"
            else:
                save_review(r.id, "rejected")
        st.toast(f"Applied {n_ok} fixes" if apply_all else "Skipped page")
        st.rerun()


def page_revisions():
    st.title("🗂 Label revisions")
    with st.form("commit"):
        name = st.text_input("Revision name (say what you fixed)", "fixed-missing-people")
        note = st.text_area("Note", "")
        if st.form_submit_button("💾 Commit current labels", type="primary"):
            st.success(f"Committed {commit_revision(name, note)}")
    revs = list_revisions()
    if revs:
        df = pd.DataFrame(revs)
        df["time"] = df["time"].map(local_time)
        st.dataframe(df[["name", "time", "train_boxes", "edits_so_far", "note"]], hide_index=True,
                     use_container_width=True)
        c = st.columns([3, 1])
        sel = c[0].selectbox("Restore revision", [r["name"] for r in revs])
        if c[1].button("↩ Restore", use_container_width=True):
            with st.spinner("Restoring train labels (val/test stay as the fixed benchmark)…"):
                restore_revision(sel)
                rev_t = next(r["time"] for r in revs if r["name"] == sel)
                # decisions made after this snapshot are undone too, so those candidates come back
                kept = {k: v for k, v in load_reviews().items() if v["t"] <= rev_t}
                REVIEWS.write_text(json.dumps(kept))
            st.success(f"Train labels restored to {sel}. Val/test unchanged.")
    if EDIT_LOG.exists():
        st.subheader("Edit log")
        log = pd.read_json(EDIT_LOG, lines=True, dtype={"image": str, "split": str})
        log["t"] = log["t"].map(local_time)
        log["cls"] = log["cls"].map(lambda c: CLASSES[int(c)] if pd.notna(c) and int(c) < 12 else c)
        st.dataframe(log.iloc[::-1], hide_index=True, use_container_width=True)
        st.bar_chart(log["action"].value_counts())


def page_evaluate():
    st.title("📊 Evaluate & submit")
    rl = runs()
    if not rl:
        st.warning("Train a run first.")
        return
    c = st.columns([2, 1, 1])
    run = c[0].selectbox("Run", rl)
    split = c[1].selectbox("Evaluate on", ["test", "val"])
    c[2].write("")
    if c[2].button("▶ Evaluate + make submission", type="primary", use_container_width=True):
        launch("lowlight.predict", ["--run", run, "--split", split], f"Evaluate {run} on {split}")

    rows = []
    for r in rl:
        for s in ("val", "test"):
            f = RUNS / r / f"eval_{s}.json"
            if f.exists():
                e = json.loads(f.read_text())
                rows.append({"run": r, "split": s, "mAP50": e["mAP50"], "mAP50-95": e["mAP50-95"],
                             "P": e["precision"], "R": e["recall"]} | e["per_class_AP50"])
    if rows:
        df = pd.DataFrame(rows)
        st.subheader("Leaderboard (held-out evaluation, mAP@0.5)")
        st.dataframe(df.sort_values("mAP50", ascending=False)[["run", "split", "mAP50", "mAP50-95", "P", "R"]]
                     .style.format(precision=4), hide_index=True, use_container_width=True)
        st.subheader("Per-class AP50")
        pc = df[df.split == split].set_index("run")[[c for c in CLASSES if c in df.columns]].T
        if not pc.empty:
            st.bar_chart(pc, stack=False, height=320)
    subs = sorted(SUBMISSIONS.glob("*.csv"), reverse=True) if SUBMISSIONS.exists() else []
    if subs:
        st.subheader("Submission files")
        s = st.selectbox("File", subs, format_func=lambda p: p.name)
        st.dataframe(pd.read_csv(s).head(10), hide_index=True, use_container_width=True)
        st.download_button("⬇ Download CSV", s.read_bytes(), file_name=s.name, mime="text/csv")


@st.cache_resource
def load_model(path: str):
    from ultralytics import YOLO as Model
    return Model(path)


def page_try():
    st.title("🖼 Try the detector")
    rl = runs()
    if not rl:
        st.warning("Train a run first.")
        return
    c = st.columns([2, 1, 1])
    run = c[0].selectbox("Run", rl)
    conf = c[1].slider("Confidence", 0.05, 0.95, 0.35)
    gamma = c[2].slider("View brightness γ", 1.0, 4.0, 1.0, 0.1)
    up = st.file_uploader("Upload a (dark) image", type=["jpg", "jpeg", "png", "bmp"])
    if up is None:
        tests = sorted((YOLO / "images" / "test").glob("*.jpg"))
        if not tests:
            return
        pick = st.select_slider("…or browse the test set", options=range(len(tests)), value=0)
        im, src = Image.open(tests[pick]), tests[pick]
    else:
        im, src = Image.open(up).convert("RGB"), None
    res = load_model(str(RUNS / run / "weights" / "best.pt")).predict(im, imgsz=640, conf=conf, verbose=False)[0]
    boxes = [(b, PALETTE[int(k)], f"{CLASSES[int(k)]} {s:.2f}")
             for b, k, s in zip(res.boxes.xywhn.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist())]
    a, b = st.columns(2)
    a.image(draw(brighten(im, gamma), boxes), caption=f"Predictions ({len(boxes)})", use_container_width=True)
    if src is not None:
        gt = read_labels(label_path("test", src.stem))
        b.image(draw(brighten(im, gamma), [(g[1:5], PALETTE[int(g[0])], CLASSES[int(g[0])]) for g in gt]),
                caption=f"Ground truth ({len(gt)})", use_container_width=True)


# ------------------------------------------------------------------ layout
PAGES = {"🏠 Overview": page_overview, "🏋️ Train": page_train, "🔍 Review labels": page_review,
         "🗂 Revisions": page_revisions, "📊 Evaluate & submit": page_evaluate, "🖼 Try it": page_try}
with st.sidebar:
    st.header("🌙 Low-Light Studio")
    page = st.radio("Go to", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.subheader("Background job")
    job_panel()
PAGES[page]()
st.divider()
job_log()
