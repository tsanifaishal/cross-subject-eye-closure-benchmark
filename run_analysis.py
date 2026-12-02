"""Langkah 3: ringkasan, uji statistik (Friedman + Wilcoxon-Holm), plot.

  python run_analysis.py                    # membaca results/per_subject_metrics_none_w5__*.csv
  python run_analysis.py --tag calibration_w5
"""
import argparse
import glob
import itertools
import os

import rankdata
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

from src.data import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--tag", default=None, help="<norm>_w<W>, default dari config")
args = ap.parse_args()

cfg = load_config(args.config)
tag = args.tag or f"{cfg['features']['normalization']}_w{cfg['window']['size_s']}"
out = cfg["output_dir"]
files = sorted(glob.glob(os.path.join(out, f"per_subject_metrics_{tag}__*.csv")), key=os.path.getmtime)
if not files:
    raise SystemExit(f"Tidak ada hasil per_subject_metrics_{tag}__*.csv di {out}/. Jalankan run_experiments.py dulu.")
print("Membaca:", *[os.path.basename(f) for f in files], sep="\n  ")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df = df.drop_duplicates(["subject", "model"], keep="last")  # hasil terbaru menang

# Subjek yang hanya punya satu kelas tidak bermakna untuk F1/AUC -> dikeluarkan
all_subj = sorted(df["subject"].unique())
two_class = df.groupby("subject")["pos_ratio"].first().between(1e-6, 1 - 1e-6)
dropped = two_class[~two_class].index.tolist()
print(f"Total subjects: {len(all_subj)} | single-class subjects excluded: {len(dropped)} {dropped}")
pd.DataFrame({"subject": dropped}).to_csv(os.path.join(out, f"excluded_single_class_{tag}.csv"), index=False)
df = df[df["subject"].isin(two_class[two_class].index)]

# 1) Tabel ringkas: mean ± std lintas subjek
summ = (df.groupby(["family", "model"])[["acc", "bal_acc", "prec", "rec", "f1", "auc"]]
        .agg(["mean", "std"]).round(4))
summ.to_csv(os.path.join(out, f"summary_mean_std_{tag}.csv"))
print(summ.to_string())

# 2) Friedman pada F1 (model x subjek)
piv = df.pivot(index="subject", columns="model", values="f1")
print(f"Subjects analysed: {len(piv.dropna())} (dropped because of NaN: {len(piv) - len(piv.dropna())})")
piv = piv.dropna()
stat, p = friedmanchisquare(*[piv[c] for c in piv.columns])
print(f"\nFriedman F1: chi2={stat:.3f}, p={p:.4g}")

# 3) Wilcoxon berpasangan + koreksi Holm
print("scipy", scipy.__version__)
fam_of = df.groupby("model")["family"].first()
rows = []
for a, b in itertools.combinations(piv.columns, 2):
    d = (piv[a] - piv[b]).values
    nz = d[d != 0]
    try:
        pv = wilcoxon(piv[a], piv[b], zero_method="wilcox").pvalue
    except ValueError:                      # all differences are 0
        pv = 1.0
    rk = rankdata(np.abs(nz))
    rp, rm = rk[nz > 0].sum(), rk[nz < 0].sum()
    same = fam_of[a] == fam_of[b]
    rows.append(dict(model_a=a, model_b=b, fam_a=fam_of[a], fam_b=fam_of[b],
                     category=("within " + fam_of[a]) if same else "between " + "-".join(sorted([fam_of[a], fam_of[b]])),
                     n_a_wins=int((d > 0).sum()), n_b_wins=int((d < 0).sum()), n_ties=int((d == 0).sum()),
                     median_diff=float(np.median(d)), mean_diff=float(d.mean()),
                     rank_biserial=float((rp - rm) / (rp + rm)) if rp + rm else 0.0, p_raw=pv))
W_ = pd.DataFrame(rows)
m, run, adj = len(W_), 0.0, {}
for rank, i in enumerate(W_["p_raw"].sort_values().index):
    run = max(run, min(1.0, (m - rank) * W_.loc[i, "p_raw"]))
    adj[i] = run
W_["p_holm"] = pd.Series(adj)
W_["significant"] = W_["p_holm"] < 0.05
W_.to_csv(os.path.join(out, f"wilcoxon_holm_full_{tag}.csv"), index=False)
W_.pivot_table(index="model_a", columns="model_b", values="p_holm").to_csv(
    os.path.join(out, f"holm_matrix_{tag}.csv"))
print(f"Total pairs: {m} | significant: {int(W_.significant.sum())}")
print(pd.crosstab(W_["category"], W_["significant"], margins=True))

# 4) Rank rata-rata
ranks = piv.rank(axis=1, ascending=False).mean().sort_values()
ranks.to_csv(os.path.join(out, f"mean_ranks_f1_{tag}.csv"))
print("\nMean rank F1 (1 = terbaik):\n", ranks.round(2).to_string())

# 5) Plot
order_m = df.groupby("model")["f1"].median().sort_values(ascending=False).index
plt.figure(figsize=(11, 4.5))
sns.boxplot(data=df, x="model", y="f1", hue="family", order=order_m, dodge=False)
plt.xticks(rotation=35, ha="right")
plt.ylabel("F1 per subjek (LOSO)")
plt.tight_layout()
plt.savefig(os.path.join(out, f"f1_boxplot_{tag}.png"), dpi=200)

plt.figure(figsize=(12, 8))
sns.heatmap(df.pivot(index="subject", columns="model", values="f1")[order_m], cmap="viridis")
plt.title("F1 per subjek x model")
plt.tight_layout()
plt.savefig(os.path.join(out, f"f1_heatmap_{tag}.png"), dpi=200)

# 6) Subjek tersulit (failure analysis)
hard = df.groupby("subject")["f1"].mean().sort_values().head(10)
hard.to_csv(os.path.join(out, f"hardest_subjects_{tag}.csv"))
print("\nSubjek tersulit:\n", hard.round(3).to_string())
