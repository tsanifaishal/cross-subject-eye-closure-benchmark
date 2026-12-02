"""Subject-level analysis (R2-5): variance partition and ICC with bootstrap CIs, paired contrasts by
prevalence stratum (F1 and prevalence-robust metrics), prevalence correlations, sensitivity to the two
hard subjects, and optional exploratory covariates (e.g., palpebral fissure height, landmark coverage).

Reads results/per_subject_metrics_<tag>__*.csv produced by run_experiments.py (the main experiment).

  python analyze_subjects.py
  python analyze_subjects.py --covariates covariates.csv     # columns: subject, pfh_mm, landmark_coverage, ...
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from src.data import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--tag", default=None)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--hard", nargs="+", type=int, default=[29, 45], help="subjects for the sensitivity analysis")
ap.add_argument("--metrics", nargs="+", default=["f1", "bal_acc", "auc"])
ap.add_argument("--covariates", default=None, help="CSV with a 'subject' column plus numeric columns")
args = ap.parse_args()
cfg = load_config(args.config)
tag = args.tag or f"{cfg['features']['normalization']}_w{cfg['window']['size_s']}"
out = cfg["output_dir"]
rs = np.random.default_rng(cfg["seed"])

files = sorted(glob.glob(os.path.join(out, f"per_subject_metrics_{tag}__*.csv")), key=os.path.getmtime)
if not files:
    raise SystemExit("No per_subject_metrics_*.csv found; run run_experiments.py first.")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df = df.drop_duplicates(["subject", "model"], keep="last")
two = df.groupby("subject")["pos_ratio"].first().between(1e-6, 1 - 1e-6)   # same rule as run_analysis.py
df = df[df["subject"].isin(two[two].index)]
fam = df.groupby("model")["family"].first()
prev = df.groupby("subject")["pos_ratio"].first()
F = df.pivot(index="subject", columns="model", values="f1").dropna()
print(f"Subjects: {len(F)} | models: {F.shape[1]}")


def partition(M):
    """Two-way ANOVA without replication on the subject x model matrix: shares of the total sum of squares,
    with the model share split into family and within-family parts, and ICC(C,1) (two-way, consistency, single measure)."""
    Y = M.values
    n, k = Y.shape
    gm = Y.mean()
    ss_sub = k * ((Y.mean(1) - gm) ** 2).sum()
    ss_mod = n * ((Y.mean(0) - gm) ** 2).sum()
    fams = fam[M.columns].values
    ss_fam = sum(n * (fams == f).sum() * (Y[:, fams == f].mean() - gm) ** 2 for f in np.unique(fams))
    ss_tot = ((Y - gm) ** 2).sum()
    ss_res = ss_tot - ss_sub - ss_mod
    ms_sub, ms_res = ss_sub / (n - 1), ss_res / ((n - 1) * (k - 1))
    return {"subject": ss_sub / ss_tot, "model": ss_mod / ss_tot, "model_family": ss_fam / ss_tot,
            "model_within_family": (ss_mod - ss_fam) / ss_tot, "interaction_plus_error": ss_res / ss_tot,
            "icc_c1": (ms_sub - ms_res) / (ms_sub + (k - 1) * ms_res)}


# 1) Variance partition and ICC, all subjects and without the hard subjects (bootstrap over subjects)
rows = []
for label, M in [("all subjects", F), (f"excluding {args.hard}", F.drop(index=args.hard, errors="ignore"))]:
    est = partition(M)
    bs = pd.DataFrame([partition(M.iloc[rs.integers(0, len(M), len(M))]) for _ in range(args.boot)])
    for key, v in est.items():
        rows.append(dict(analysis=label, component=key, estimate=v,
                         ci_lo=bs[key].quantile(0.025), ci_hi=bs[key].quantile(0.975), n_subjects=len(M)))
VP = pd.DataFrame(rows).round(4)
VP.to_csv(os.path.join(out, f"variance_partition_{tag}.csv"), index=False)
print("\n", VP.to_string(index=False))
print(f"\nSD of subject-mean F1: {F.mean(axis=1).std():.3f} | SD of model-mean F1: {F.mean(axis=0).std():.3f}")


# 2) Paired family contrasts by prevalence stratum (F1 and prevalence-robust metrics)
def fam_means(metric):
    M = df.pivot(index="subject", columns="model", values=metric)
    return M.T.groupby(fam[M.columns].values).mean().T


strata = pd.cut(prev, [0, 0.25, 0.5, 1.0001], right=False, labels=["<0.25", "0.25-<0.50", ">=0.50"])
CONTR = [("dl", "ml"), ("dl", "threshold"), ("ml", "threshold")]
rows, crow = [], []
for metric in args.metrics:
    if metric not in df.columns:
        continue
    FM = fam_means(metric)
    for subset, subs in [("all subjects", FM.index), (f"excluding {args.hard}", FM.index.difference(args.hard))]:
        for sname in ["all", "<0.25", "0.25-<0.50", ">=0.50"]:
            ids = [s for s in subs if sname == "all" or strata.get(s) == sname]
            for a, b in CONTR:
                d = (FM.loc[ids, a] - FM.loc[ids, b]).dropna().values
                if len(d) < 3:
                    continue
                bs = np.array([d[rs.integers(0, len(d), len(d))].mean() for _ in range(args.boot)])
                rows.append(dict(metric=metric, subjects=subset, stratum=sname, contrast=f"{a} - {b}", n=len(d),
                                 mean_diff=d.mean(), median_diff=np.median(d),
                                 ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
        if subset == "all subjects":      # Spearman correlation of the gap with prevalence + bootstrap CI
            for a, b in CONTR:
                g = (FM[a] - FM[b]).dropna()
                p_ = prev.reindex(g.index).values
                r = spearmanr(p_, g.values)
                idx = [rs.integers(0, len(g), len(g)) for _ in range(args.boot // 4)]
                bs = np.array([spearmanr(p_[i], g.values[i])[0] for i in idx])
                crow.append(dict(metric=metric, contrast=f"{a} - {b}", n=len(g), spearman_rho=r[0], p=r[1],
                                 ci_lo=np.nanpercentile(bs, 2.5), ci_hi=np.nanpercentile(bs, 97.5)))
ST = pd.DataFrame(rows).round(4)
ST.to_csv(os.path.join(out, f"strata_contrasts_{tag}.csv"), index=False)
CR = pd.DataFrame(crow).round(4)
CR.to_csv(os.path.join(out, f"prevalence_gap_correlation_{tag}.csv"), index=False)
print("\n", ST[ST.subjects == "all subjects"].to_string(index=False))
print("\n", CR.to_string(index=False))
print("\nStratum sizes:", strata.value_counts().to_dict())

# 3) Optional exploratory covariates (palpebral fissure height, landmark coverage, ...)
if args.covariates:
    cov = pd.read_csv(args.covariates).set_index("subject")
    FM = fam_means("f1")
    mean_f1, gap = F.mean(axis=1), (FM["dl"] - FM["ml"])

    def partial(x, y, z):
        rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
        A = np.c_[np.ones(len(rz)), rz]
        res = lambda v: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
        return np.corrcoef(res(rx), res(ry))[0, 1]

    rows = []
    for c in cov.select_dtypes("number").columns:
        x = cov[c].reindex(F.index)
        ok = x.notna().values
        xv, f1v = x.values[ok], mean_f1.values[ok]
        pv, gv = prev.reindex(F.index).values[ok], gap.reindex(F.index).values[ok]
        idx = [rs.integers(0, ok.sum(), ok.sum()) for _ in range(args.boot // 4)]
        bs = np.array([partial(xv[i], f1v[i], pv[i]) for i in idx])
        rows.append(dict(covariate=c, n=int(ok.sum()),
                         rho_vs_mean_f1=spearmanr(xv, f1v)[0], p_vs_mean_f1=spearmanr(xv, f1v)[1],
                         rho_vs_prevalence=spearmanr(xv, pv)[0], rho_vs_dl_minus_ml=spearmanr(xv, gv)[0],
                         partial_rho_vs_mean_f1_given_prevalence=partial(xv, f1v, pv),
                         partial_ci_lo=np.nanpercentile(bs, 2.5), partial_ci_hi=np.nanpercentile(bs, 97.5),
                         note="exploratory"))
    CV = pd.DataFrame(rows).round(4)
    CV.to_csv(os.path.join(out, f"covariates_exploratory_{tag}.csv"), index=False)
    print("\n", CV.to_string(index=False))
print("Done.")