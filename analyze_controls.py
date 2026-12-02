"""Control analysis (R2-1, R2-2, R2-5, R2-6): matched operating points, false-alarm budgets,
PR curves, and paired subject-level bootstrap CIs.

  python analyze_controls.py
  python analyze_controls.py --margin 0.02 --boot 10000
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from src.data import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--tag", default=None)
ap.add_argument("--boot", type=int, default=10000)
ap.add_argument("--margin", type=float, default=0.02, help="equivalence margin (F1 difference)")
args = ap.parse_args()
cfg = load_config(args.config)
tag = args.tag or f"{cfg['features']['normalization']}_w{cfg['window']['size_s']}"
out = cfg["output_dir"]
rs = np.random.default_rng(cfg["seed"])

# Reported contrasts: ((suite, model, rule), (suite, model, rule)).
# 'family:dl' = mean over the models of that family. Adjust model names to your config.yaml.
# Rules: default | f1_val | fpr5 | fpr10
CONTRASTS = {
    "DL vs ML (default)":             (("base", "family:dl", "default"), ("base", "family:ml", "default")),
    "DL vs ML (F1 threshold on val)": (("base", "family:dl", "f1_val"),  ("base", "family:ml", "f1_val")),
    "DL vs ML (FPR 5%)":              (("base", "family:dl", "fpr5"),    ("base", "family:ml", "fpr5")),
    "GRU vs LightGBM (default)":      (("base", "gru", "default"),       ("base", "lightgbm", "default")),
    "GRU vs LightGBM (F1 thr. val)":  (("base", "gru", "f1_val"),        ("base", "lightgbm", "f1_val")),
    "GRU vs LightGBM flat-seq":       (("base", "gru", "default"),       ("flat_seq", "lightgbm", "default")),
    "GRU vs GRU shuffled":            (("base", "gru", "default"),       ("shuffled", "gru", "default")),
    "GRU vs GRU single-second":       (("base", "gru", "default"),       ("single_sec", "gru", "default")),
    "global_ear_opt vs alpha_tuned":  (("base", "global_ear_opt", "default"), ("base", "adaptive_alpha_tuned", "default")),
}
PR_MODELS = [("base", "gru"), ("base", "lightgbm"), ("base", "global_ear_opt")]

files = sorted(glob.glob(os.path.join(out, f"scores_{tag}__*.csv.gz")))
if not files:
    raise SystemExit("No scores_*.csv.gz found; run run_controls.py first.")
S = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def f1_grid(y, s, thr):
    P = s[:, None] >= thr[None, :]
    tp = (P & (y[:, None] == 1)).sum(0)
    fp = (P & (y[:, None] == 0)).sum(0)
    fn = ((~P) & (y[:, None] == 1)).sum(0)
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)


def pick_thr_f1(val):
    """Threshold maximising the MEAN per-subject F1 on the validation subjects (fit/val data only)."""
    thr = np.unique(np.quantile(val.score.values, np.linspace(0, 1, 201)))
    f = np.mean([f1_grid(d.y.values, d.score.values, thr) for _, d in val.groupby("subject")], axis=0)
    best = np.flatnonzero(f == f.max())
    return thr[best[len(best) // 2]]  # ties -> take the middle one


def metrics(y, pred, s):
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    d = 2 * tp + fp + fn
    both = len(np.unique(y)) == 2
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, f1=2 * tp / d if d else 0.0,
                prec=tp / (tp + fp) if tp + fp else 0.0, rec=tp / (tp + fn) if tp + fn else 0.0,
                fpr=fp / (fp + tn) if fp + tn else np.nan,
                ap=average_precision_score(y, s) if both else np.nan,
                auc=roc_auc_score(y, s) if both else np.nan)


rows = []
for (suite, fam, model, fold), grp in S.groupby(["suite", "family", "model", "test_subject"]):
    va, te = grp[grp.split == "val"], grp[grp.split == "test"]
    yt, st = te.y.values, te.score.values
    neg = va.score.values[va.y.values == 0]
    rules = {"default": (te.pred_native.values.astype(int), np.nan),
             "f1_val": (None, pick_thr_f1(va)),
             "fpr5": (None, np.quantile(neg, 0.95)),
             "fpr10": (None, np.quantile(neg, 0.90))}
    for rule, (pred, thr) in rules.items():
        if pred is None:
            pred = (st >= thr).astype(int) if rule == "f1_val" else (st > thr).astype(int)
        rows.append(dict(suite=suite, family=fam, model=model, subject=fold, rule=rule, thr=thr,
                         n_pos=int(yt.sum()), n_neg=int((1 - yt).sum()), **metrics(yt, pred, st)))
P = pd.DataFrame(rows)
P.to_csv(os.path.join(out, f"per_subject_matched_{tag}.csv"), index=False)   # machine-readable table (R1-7)

# 1) Summary: mean ± SD, number of F1=0 cases, realised FPR
summ = (P.groupby(["suite", "family", "model", "rule"])
        .agg(f1=("f1", "mean"), f1_sd=("f1", "std"), prec=("prec", "mean"), rec=("rec", "mean"),
             fpr=("fpr", "mean"), ap=("ap", "mean"), auc=("auc", "mean"),
             n_zero_f1=("f1", lambda v: int((v == 0).sum())), n_subj=("f1", "size")).round(4))
summ.to_csv(os.path.join(out, f"summary_matched_{tag}.csv"))
pd.set_option("display.width", 220)
print(summ.to_string())


# 2) Paired contrasts: subject-level bootstrap (95% percentile CI), mean/median difference, equivalence margin
def vec(suite, model, rule, frame):
    d = frame[(frame.suite == suite) & (frame.rule == rule)]
    if model.startswith("family:"):
        d = d[d.family == model.split(":")[1]]
        return d.groupby("subject")["f1"].mean()
    return d[d.model == model].set_index("subject")["f1"]


res = []
for name, (a, b) in CONTRASTS.items():
    va_, vb_ = vec(*a, P), vec(*b, P)
    j = va_.index.intersection(vb_.index)
    if len(j) < 3:
        continue
    diff = (va_[j] - vb_[j]).values
    bs = np.array([diff[rs.integers(0, len(diff), len(diff))].mean() for _ in range(args.boot)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    res.append(dict(contrast=name, n=len(diff), mean_diff=diff.mean(), median_diff=np.median(diff),
                    ci_lo=lo, ci_hi=hi, a_better=int((diff > 0).sum()), b_better=int((diff < 0).sum()),
                    ties=int((diff == 0).sum()),
                    conclusion=("A better" if lo > 0 else "B better" if hi < 0 else
                                f"equivalent (CI within ±{args.margin})" if -args.margin < lo and hi < args.margin
                                else "inconclusive")))
C = pd.DataFrame(res).round(4)
C.to_csv(os.path.join(out, f"paired_contrasts_{tag}.csv"), index=False)
print("\n", C.to_string(index=False))

# 3) Sensitivity to the two hard subjects: repeat the contrasts without subjects 29 and 45
Px = P[~P.subject.isin([29, 45])]
res2 = []
for name, (a, b) in CONTRASTS.items():
    va_, vb_ = vec(*a, Px), vec(*b, Px)
    j = va_.index.intersection(vb_.index)
    if len(j) >= 3:
        res2.append(dict(contrast=name, n=len(j), mean_diff_excl_29_45=(va_[j] - vb_[j]).mean()))
pd.DataFrame(res2).round(4).to_csv(os.path.join(out, f"paired_contrasts_excl29_45_{tag}.csv"), index=False)

# 4) Zero-F1 cases per decision rule
Pb = P[P.suite == "base"]
Pb[Pb.f1 == 0].groupby(["rule", "model"]).subject.apply(list).reset_index().to_csv(
    os.path.join(out, f"zero_f1_cases_{tag}.csv"), index=False)
print("\nNumber of F1=0 cases per rule:\n", Pb.groupby("rule")["f1"].apply(lambda v: int((v == 0).sum())).to_string())

# 5) Pooled PR curves (scores come from different fold models -> indicative) + AP CI via subject bootstrap
T = S[S.split == "test"]
plt.figure(figsize=(5.2, 4.2))
for suite, model in PR_MODELS:
    d = T[(T.suite == suite) & (T.model == model)]
    if d.empty:
        continue
    pr, rc, _ = precision_recall_curve(d.y, d.score)
    groups = [v for _, v in d.groupby("subject")]
    aps = []
    for _ in range(300):
        b = pd.concat([groups[i] for i in rs.integers(0, len(groups), len(groups))])
        aps.append(average_precision_score(b.y, b.score))
    plt.plot(rc, pr, label=f"{model} (AP {average_precision_score(d.y, d.score):.3f} "
                           f"[{np.percentile(aps, 2.5):.3f}, {np.percentile(aps, 97.5):.3f}])")
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.legend(fontsize=7); plt.tight_layout()
plt.savefig(os.path.join(out, f"pr_curves_{tag}.png"), dpi=300)
print("Done.")