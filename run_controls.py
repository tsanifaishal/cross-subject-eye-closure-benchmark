"""Control experiments for the revision (R2-1, R2-2, R1-5, R1-7).

All models are trained ONLY on the 'fit' subjects (training subjects minus the 5 validation
subjects), so validation-subject scores are out-of-sample and can be used to select thresholds.
Continuous scores for validation and test subjects are saved. Folds and validation subjects are
identical to run_experiments.py.

  python run_controls.py --max-subjects 6                    # quick test
  python run_controls.py --ear-pattern "ear_avg"             # full run, all suites
  python run_controls.py --suites base                       # a single suite
Output: results/scores_<norm>_w<W>__<suite>__<family>.csv.gz, folds_*.csv, timing_*.csv
"""
import argparse
import os
import re
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--suites", nargs="+", default=["base", "ear_only", "flat_seq", "single_sec", "shuffled"])
ap.add_argument("--families", nargs="+", default=None)
ap.add_argument("--max-subjects", type=int, default=None)
ap.add_argument("--norm", choices=["none", "calibration"], default=None)
ap.add_argument("--window", type=int, default=None)
ap.add_argument("--ear-pattern", default=None,
                help="regex for the EAR feature column names (averaged left/right EAR) for the ear_only suite")
ap.add_argument("--child", action="store_true")
args = ap.parse_args()

# models per suite; 'base' = all models in the config. Adjust the names to your config.yaml.
SUITES = {
    "base":       {"threshold": "ALL", "ml": "ALL", "dl": "ALL"},
    "ear_only":   {"ml": ["logreg", "lightgbm"], "dl": ["gru"]},
    "flat_seq":   {"ml": ["logreg", "lightgbm"]},
    "single_sec": {"ml": ["logreg", "lightgbm"], "dl": ["gru"]},
    "shuffled":   {"dl": ["gru"]},
}

if not args.child:  # parent: each (suite, family) runs in its own process (avoids OpenMP/PyTorch clashes)
    base = [sys.executable, os.path.abspath(__file__), "--config", args.config, "--child"]
    for flag, val in [("--max-subjects", args.max_subjects), ("--norm", args.norm),
                      ("--window", args.window), ("--ear-pattern", args.ear_pattern)]:
        if val is not None:
            base += [flag, str(val)]
    for suite in args.suites:
        for fam in SUITES[suite]:
            if args.families and fam not in args.families:
                continue
            print(f"\n===== suite={suite} family={fam} =====", flush=True)
            rc = subprocess.run(base + ["--suites", suite, "--families", fam]).returncode
            if rc != 0:
                print(f"[!] suite={suite} family={fam} exited with code {rc}; continuing.", flush=True)
    sys.exit(0)

SUITE, FAM = args.suites[0], args.families[0]
if FAM != "dl":
    os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data import (feature_columns, find_subjects, load_all, load_config,
                      make_windows, window_stats)
from src.models import DLWrapper, make_ml, make_threshold

cfg = load_config(args.config)
norm = args.norm or cfg["features"]["normalization"]
W = args.window or cfg["window"]["size_s"]
rng = np.random.default_rng(cfg["seed"])          # same as run_experiments.py
os.makedirs(cfg["output_dir"], exist_ok=True)

subs = find_subjects(cfg)
if args.max_subjects:
    subs = subs[:args.max_subjects]
data, calib = load_all(cfg, norm, subs)
feat_cols = feature_columns(data)
X, y, g, E, MU, SD = make_windows(data, feat_cols, W, calib)
Xs = window_stats(X)
subjects = sorted(np.unique(g))


def build_inputs(suite):
    """-> (seq for DL: (N,T,F'), tab for ML: (N,D))"""
    if suite == "base":
        return X, Xs
    if suite == "ear_only":
        if not args.ear_pattern:
            sys.exit("suite ear_only needs --ear-pattern. Feature columns:\n  " + "\n  ".join(feat_cols))
        idx = [i for i, c in enumerate(feat_cols) if re.search(args.ear_pattern, c)]
        if not idx:
            sys.exit(f"--ear-pattern matches no column:\n  " + "\n  ".join(feat_cols))
        print("EAR-only columns:", [feat_cols[i] for i in idx], flush=True)
        s = X[:, :, idx]
        return s, s.reshape(len(s), -1)
    if suite == "flat_seq":       # order preserved, no pooling
        return X, X.reshape(len(X), -1)
    if suite == "single_sec":     # current second only
        return X[:, -1:, :], X[:, -1, :]
    if suite == "shuffled":       # order of seconds shuffled (one fixed permutation per sample, train+test)
        r = np.random.default_rng(cfg["seed"])
        order = np.argsort(r.random(X.shape[:2]), axis=1)
        Xsh = np.take_along_axis(X, order[:, :, None], axis=1)
        return Xsh, Xsh.reshape(len(Xsh), -1)
    raise ValueError(suite)


seq, tab = build_inputs(SUITE)
spec = SUITES[SUITE][FAM]
names = cfg["models"][FAM] if spec == "ALL" else spec
missing = [n for n in names if n not in cfg["models"][FAM]]
if missing:
    sys.exit(f"Models {missing} are not in config['models']['{FAM}']; edit SUITES in run_controls.py")
tag = f"{norm}_w{W}"
out = os.path.join(cfg["output_dir"], f"scores_{tag}__{SUITE}__{FAM}.csv.gz")
print(f"suite={SUITE} family={FAM} models={names} | seq={seq.shape} tab={tab.shape}", flush=True)

rows, timing, folds, skipped = [], [], [], set()
for fold, test_sub in enumerate(tqdm(subjects, desc=f"{SUITE}-{FAM}")):
    te = g == test_sub
    tr_subs = [s for s in subjects if s != test_sub]
    n_val = min(cfg["cv"]["inner_val_subjects"], max(1, len(tr_subs) // 4))
    val_subs = list(rng.choice(tr_subs, n_val, replace=False))
    tr = np.isin(g, [s for s in tr_subs if s not in val_subs])
    va = np.isin(g, val_subs)
    folds.append(dict(test_subject=test_sub, val_subjects=" ".join(map(str, val_subs))))

    for name in names:
        if name in skipped:
            continue
        t0 = time.time()
        if FAM == "threshold":
            mdl = make_threshold(name).fit(E[tr], y[tr], MU[tr], SD[tr])
            t1 = time.time()
            score = lambda m: mdl.predict_proba(E[m], MU[m], SD[m])
            native = mdl.predict(E[te], MU[te], SD[te])
        elif FAM == "ml":
            try:
                mdl = make_ml(name, cfg["seed"]).fit(tab[tr], y[tr])
            except Exception as e:
                skipped.add(name)
                tqdm.write(f"[!] {name} skipped: {str(e).strip().splitlines()[0][:120]}")
                continue
            t1 = time.time()
            if hasattr(mdl, "predict_proba"):
                score = lambda m: mdl.predict_proba(tab[m])[:, 1]
            else:
                score = lambda m: mdl.decision_function(tab[m])
            native = mdl.predict(tab[te])
        else:
            d = cfg["dl"]
            mdl = DLWrapper(name, seq.shape[2], seq.shape[1], d["epochs"], d["batch_size"],
                            d["lr"], d["patience"], cfg["seed"]).fit(seq[tr], y[tr], seq[va], y[va])
            t1 = time.time()
            score = lambda m: mdl.predict_proba(seq[m])
            native = (mdl.predict_proba(seq[te]) >= 0.5).astype(int)
        s_va, s_te = score(va), score(te)
        t2 = time.time()
        timing.append(dict(suite=SUITE, family=FAM, model=name, test_subject=test_sub,
                           fit_s=t1 - t0, predict_s=t2 - t1))
        for split, m, s, p in [("val", va, s_va, -1), ("test", te, s_te, native)]:
            rows.append(pd.DataFrame(dict(suite=SUITE, family=FAM, model=name, test_subject=test_sub,
                                          split=split, subject=g[m], idx=np.flatnonzero(m), y=y[m],
                                          score=s, pred_native=p)))
    if (fold + 1) % 10 == 0 or fold == len(subjects) - 1:
        pd.concat(rows).to_csv(out, index=False)

pd.DataFrame(timing).to_csv(out.replace("scores_", "timing_").replace(".csv.gz", ".csv"), index=False)
if SUITE == "base" and FAM == "threshold":   # fold/validation assignment only needs to be saved once
    pd.DataFrame(folds).to_csv(os.path.join(cfg["output_dir"], f"folds_{tag}.csv"), index=False)
print("Done ->", out)