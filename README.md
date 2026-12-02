{\rtf1\ansi\ansicpg1252\cocoartf2907
\cocoatextscaling0\cocoaplatform0{\fonttbl\f0\fswiss\fcharset0 Helvetica;}
{\colortbl;\red255\green255\blue255;}
{\*\expandedcolortbl;;}
\paperw11900\paperh16840\margl1440\margr1440\vieww11520\viewh8400\viewkind0
\pard\tx720\tx1440\tx2160\tx2880\tx3600\tx4320\tx5040\tx5760\tx6480\tx7200\tx7920\tx8640\pardirnatural\partightenfactor0

\f0\fs24 \cf0 # Cross-Subject Eye Closure Detection Benchmark\
\
Official code, de-identified feature dataset, and per-subject evaluation outputs for the study:\
\
> **A Comparative Study of Threshold-Based, Classical Machine Learning, and Deep Learning Models for Cross-Subject Eye Closure Detection from Eye Features**  \
> M Tsani Faishal Azhar, Surya Michrandi Nasution, Reza Rendian Septiawan  \
> *School of Electrical Engineering, Telkom University, Bandung, Indonesia*\
\
---\
\
## Overview\
\
This repository benchmarks **16 complete pipelines** across three model families for per-second eye closure detection on **50 subjects** under a strict **Leave-One-Subject-Out (LOSO)** cross-validation protocol (`seed = 42`) with independent manual per-second ground-truth labels:\
\
1. **Threshold-Based Rules (5 models):** `fixed_ear` (0.21), `global_ear_opt`, `adaptive_k2` ($\\mu - 2\\sigma$), `adaptive_k_tuned` ($\\mu - k\\sigma$), and `adaptive_alpha_tuned` ($\\alpha \\cdot \\mu$).\
2. **Classical Machine Learning (6 models):** `logreg`, `svm_rbf`, `random_forest`, `xgboost`, `lightgbm`, and `mlp` (trained on 7 pooled window statistics per feature over a causal $W = 5\\text\{ s\}$ window).\
3. **Deep Learning Sequence Models (5 models):** `cnn1d`, `lstm`, `gru`, `tcn`, and `cnn_lstm` (trained on ordered $5 \\times F$ per-second feature sequences with subject-level early-stopping validation).\
\
In addition to the main benchmark, the repository includes scripts for **representation-matched controls** (flattened order-preserving windows, single-second ablation, and time-order shuffling), **operating-point controls** (validation F1 tuning and 5%/10% false-alarm budgets), **two-way variance decomposition / $\\text\{ICC\}(C,1)$**, and **exploratory anatomical covariate analysis** (palpebral fissure height and landmark detection coverage).\
\
---\
\
## Repository Structure\
\
```text\
cross-subject-eye-closure-benchmark/\
\uc0\u9500 \u9472 \u9472  README.md\
\uc0\u9500 \u9472 \u9472  requirements.txt\
\uc0\u9500 \u9472 \u9472  config.yaml\
\uc0\u9500 \u9472 \u9472  src/\
\uc0\u9474    \u9500 \u9472 \u9472  data.py                  # Frame-to-second aggregation, label mapping, causal W=5s windowing\
\uc0\u9474    \u9492 \u9472 \u9472  models.py                # Threshold, classical ML, and PyTorch deep learning model wrappers\
\uc0\u9500 \u9472 \u9472  run_experiments.py           # Main 50-fold LOSO benchmark across all 16 pipelines\
\uc0\u9500 \u9472 \u9472  run_analysis.py              # Summary tables, Friedman test, Wilcoxon-Holm matrix, and plots\
\uc0\u9500 \u9472 \u9472  run_controls.py              # Representation-matched and operating-point control experiments\
\uc0\u9500 \u9472 \u9472  analyze_controls.py          # Paired subject-level bootstrap CIs, equivalence tests, and PR curves\
\uc0\u9500 \u9472 \u9472  analyze_subjects.py          # Two-way ANOVA variance partition, ICC(C,1), prevalence strata, and covariates\
\uc0\u9500 \u9472 \u9472  data/\
\uc0\u9474    \u9500 \u9472 \u9472  covariates.csv           # De-identified subject-level covariates (pfh_mm, landmark_coverage)\
\uc0\u9474    \u9492 \u9472 \u9472  subjects/\
\uc0\u9474        \u9500 \u9472 \u9472  Subject_01/\
\uc0\u9474        \u9474    \u9500 \u9472 \u9472  features_auto_label.csv\
\uc0\u9474        \u9474    \u9500 \u9472 \u9472  labels_per_second_manual.csv\
\uc0\u9474        \u9474    \u9492 \u9472 \u9472  metadata.json\
\uc0\u9474        \u9492 \u9472 \u9472  ... (Subject_01 to Subject_50)\
\uc0\u9492 \u9472 \u9472  results/}