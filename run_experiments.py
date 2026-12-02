"""Langkah 2: eksperimen Leave-One-Subject-Out (LOSO) untuk semua model.

  python run_experiments.py --max-subjects 6          # uji cepat
  python run_experiments.py                           # penuh (tiap keluarga model di proses terpisah)
  python run_experiments.py --norm calibration        # fitur dinormalisasi kalibrasi
  python run_experiments.py --families ml --models logreg random_forest   # model tertentu saja
  python run_experiments.py --window 10 --families ml dl

Tiap keluarga model dijalankan di proses sendiri supaya runtime OpenMP XGBoost/LightGBM
tidak bentrok dengan PyTorch (penyebab macet di macOS).
Hasil: results/per_subject_metrics_<norm>_w<W>__<keluarga>.csv
"""
import argparse
import os
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--families", nargs="+", default=["threshold", "ml", "dl"])
ap.add_argument("--models", nargs="+", default=None, help="batasi ke model tertentu")
ap.add_argument("--max-subjects", type=int, default=None, help="untuk uji cepat")
ap.add_argument("--norm", choices=["none", "calibration"], default=None)
ap.add_argument("--window", type=int, default=None, help="konteks (detik)")
args = ap.parse_args()

# ---- Beberapa keluarga -> jalankan masing-masing di proses terpisah
if len(args.families) > 1:
    base = [sys.executable, os.path.abspath(__file__), "--config", args.config]
    for flag, val in [("--max-subjects", args.max_subjects), ("--norm", args.norm), ("--window", args.window)]:
        if val is not None:
            base += [flag, str(val)]
    if args.models:
        base += ["--models", *args.models]
    for fam in args.families:
        print(f"\n===== Keluarga model: {fam} =====", flush=True)
        rc = subprocess.run(base + ["--families", fam]).returncode
        if rc != 0:
            print(f"[!] Keluarga '{fam}' berhenti dengan kode {rc}; lanjut ke berikutnya.", flush=True)
    sys.exit(0)

FAM = args.families[0]
if FAM != "dl":  # ML klasik: satu thread cukup untuk data sekecil ini dan menghindari deadlock OpenMP
    os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from tqdm import tqdm

from src.data import (feature_columns, find_subjects, load_all, load_config,
                      make_windows, window_stats)
from src.models import DLWrapper, make_ml, make_threshold

cfg = load_config(args.config)
norm = args.norm or cfg["features"]["normalization"]
W = args.window or cfg["window"]["size_s"]
rng = np.random.default_rng(cfg["seed"])
os.makedirs(cfg["output_dir"], exist_ok=True)

subs = find_subjects(cfg)
if args.max_subjects:
    subs = subs[:args.max_subjects]
data, calib = load_all(cfg, norm, subs)
feat_cols = feature_columns(data)
print(f"Normalisasi: {norm} | konteks: {W} s | fitur per detik: {len(feat_cols)}", flush=True)

X, y, g, E, MU, SD = make_windows(data, feat_cols, W, calib)
Xs = window_stats(X)
subjects = sorted(np.unique(g))
print(f"Sampel: {len(X)} | subjek: {len(subjects)} | rasio eyes_closed: {y.mean():.3f}", flush=True)


def metrics(yt, yp, prob=None):
    m = dict(acc=accuracy_score(yt, yp), bal_acc=balanced_accuracy_score(yt, yp),
             prec=precision_score(yt, yp, zero_division=0),
             rec=recall_score(yt, yp, zero_division=0),
             f1=f1_score(yt, yp, zero_division=0))
    if prob is not None and len(np.unique(yt)) == 2:
        m["auc"] = roc_auc_score(yt, prob)
    return m


names = [n for n in cfg["models"][FAM] if not args.models or n in args.models]
if not names:
    sys.exit(f"Tidak ada model '{FAM}' yang cocok dengan --models {args.models}")
tag = f"{norm}_w{W}"
suffix = "" if not args.models else "_" + "-".join(args.models)
out_path = os.path.join(cfg["output_dir"], f"per_subject_metrics_{tag}__{FAM}{suffix}.csv")
print(f"Model ({FAM}): {names}", flush=True)

rows, skipped = [], {}
bar = tqdm(subjects, desc=f"LOSO-{FAM}")
for fold, test_sub in enumerate(bar):
    te = g == test_sub
    tr_subs = [s for s in subjects if s != test_sub]
    n_val = min(cfg["cv"]["inner_val_subjects"], max(1, len(tr_subs) // 4))
    val_subs = list(rng.choice(tr_subs, n_val, replace=False))
    tr = np.isin(g, [s for s in tr_subs if s not in val_subs])
    va = np.isin(g, val_subs)
    full_tr = np.isin(g, tr_subs)

    for name in names:
        if name in skipped:
            continue
        bar.set_postfix_str(f"{test_sub} {name}")
        if fold == 0:
            tqdm.write(f"  mulai: {name} ...")
        t0 = time.time()
        prob = None
        if FAM == "threshold":
            mdl = make_threshold(name).fit(E[full_tr], y[full_tr], MU[full_tr], SD[full_tr])
            prob = mdl.predict_proba(E[te], MU[te], SD[te])
            pred = mdl.predict(E[te], MU[te], SD[te])
        elif FAM == "ml":
            try:
                mdl = make_ml(name, cfg["seed"]).fit(Xs[full_tr], y[full_tr])
            except Exception as e:  # mis. libomp belum terpasang untuk xgboost/lightgbm
                skipped[name] = str(e).strip().splitlines()[0][:120]
                tqdm.write(f"[!] Model '{name}' dilewati: {skipped[name]}")
                continue
            pred = mdl.predict(Xs[te])
            if hasattr(mdl, "predict_proba"):
                prob = mdl.predict_proba(Xs[te])[:, 1]
            elif hasattr(mdl, "decision_function"):
                prob = mdl.decision_function(Xs[te])
        else:
            d = cfg["dl"]
            mdl = DLWrapper(name, X.shape[2], X.shape[1], d["epochs"], d["batch_size"],
                            d["lr"], d["patience"], cfg["seed"]).fit(X[tr], y[tr], X[va], y[va])
            prob = mdl.predict_proba(X[te])
            pred = (prob >= 0.5).astype(int)
        res = metrics(y[te], pred, prob)
        rows.append(dict(subject=test_sub, family=FAM, model=name, n_test=int(te.sum()),
                         pos_ratio=float(y[te].mean()), fit_predict_s=time.time() - t0, **res))
        if fold == 0:
            tqdm.write(f"  selesai: {name}  F1={res['f1']:.3f}  ({time.time() - t0:.1f}s)")
    pd.DataFrame(rows).to_csv(out_path, index=False)  # simpan inkremental

print("Selesai ->", out_path)
if skipped:
    print("Model yang dilewati (tidak ada di hasil):", ", ".join(skipped))
    print("Untuk xgboost/lightgbm di Mac:  brew install libomp  lalu jalankan ulang.")
