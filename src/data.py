"""Loader dataset: fitur per-frame -> fitur per-detik, label manual, windowing.

Format per folder subjek (Subject_XX):
  features_auto_label.csv      per-frame: subject, frame, time_sec, ear_left, ear_right,
                               ear_avg, mar, moe, face_detected, label(otomatis, diabaikan)
  labels_per_second_manual.csv subject, second, label  (calibration|normal|eyes_closed|yawning),
                               urutan baris boleh acak
  metadata.json, thresholds.csv  durasi kalibrasi, statistik kalibrasi
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import yaml

AGG = ["mean", "min", "max", "std"]
NON_FEATURE = {"second", "label"}


# ------------------------------------------------------------------ config
def load_config(path="config.yaml"):
    cfg = yaml.safe_load(open(path))
    cfg["_dir"] = os.path.dirname(os.path.abspath(path))
    return cfg


def find_subjects(cfg):
    tried = []
    for cand in [cfg["dataset_root"]] + list(cfg.get("dataset_fallbacks") or []):
        p = os.path.expanduser(cand)
        if not os.path.isabs(p):
            p = os.path.join(cfg["_dir"], p)
        tried.append(p)
        subs = [s for s in sorted(glob.glob(os.path.join(p, cfg["subject_glob"]))) if os.path.isdir(s)]
        if subs:
            print(f"Dataset: {p} ({len(subs)} subjek)")
            return subs
    raise FileNotFoundError("Folder subjek tidak ditemukan. Dicoba:\n  " + "\n  ".join(tried)
                            + "\nCek dataset_root di config.yaml.")


def _one(sub_dir, pattern):
    m = sorted(glob.glob(os.path.join(sub_dir, pattern)))
    if not m:
        raise FileNotFoundError(f"{os.path.basename(sub_dir)}: file '{pattern}' tidak ditemukan")
    return m[0]


# ------------------------------------------------------------------ label
def map_labels(raw, cfg):
    """Series teks -> array int: 0 normal, 1 eyes_closed, -1 tidak dipakai sebagai target."""
    lm = {str(k).strip().lower(): v for k, v in (cfg.get("label_map") or {}).items()}
    lm.setdefault("nan", "drop")
    s = raw.astype(str).str.strip().str.lower()
    unknown = sorted(set(s.unique()) - set(lm))
    if unknown:
        raise ValueError(f"Nilai label tidak dikenali: {unknown}. Tambahkan ke label_map di config.yaml.")
    return np.array([-1 if str(lm[v]).lower() == "drop" else int(lm[v]) for v in s])


# ------------------------------------------------------------------ per subjek
def _calibration_s(sub_dir, cfg):
    mp = os.path.join(sub_dir, cfg["files"]["metadata"])
    if os.path.exists(mp):
        try:
            return float(json.load(open(mp))["calibration_duration"])
        except (KeyError, ValueError, json.JSONDecodeError):
            pass
    return float(cfg.get("calibration_s", 15))


def _aggregate(fr, cols, stats):
    f = fr[cols].copy()
    if stats:
        for k in cols:
            m, s = stats[k]
            f[k] = ((f[k] - m) / s).clip(-10, 10)
    f["second"] = fr["second"].values
    g = f.groupby("second")
    parts = []
    for k in cols:
        a = g[k].agg(AGG)
        a.columns = [f"{k}_{x}" for x in AGG]
        parts.append(a)
    out = pd.concat(parts, axis=1)
    return out.fillna({c: 0.0 for c in out.columns if c.endswith("_std")})


def load_subject(sub_dir, cfg, norm="none"):
    sid = os.path.basename(sub_dir)
    c = cfg["columns"]
    cols, ear = c["frame_features"], c["ear"]

    fr = pd.read_csv(_one(sub_dir, cfg["files"]["features"]))
    man = pd.read_csv(_one(sub_dir, cfg["files"]["manual_labels"]))
    if c.get("face_detected") in fr.columns:
        fr = fr[fr[c["face_detected"]] == 1]
    fr = fr.dropna(subset=cols).copy()
    fr["second"] = np.floor(fr[c["time"]]).astype(int)

    calib_s = _calibration_s(sub_dir, cfg)
    cal = fr[fr["second"] < calib_s]
    if len(cal) < 30:
        raise ValueError(f"{sid}: frame kalibrasi terlalu sedikit ({len(cal)})")
    stats = {k: (float(cal[k].mean()), float(cal[k].std()) + 1e-6) for k in cols}
    mu, sd = stats[ear]

    out = _aggregate(fr, cols, stats if norm == "calibration" else None)
    fr["_cf"] = (fr[ear] < cfg["fixed_ear_threshold"]).astype(float)
    out["closed_frac_fixed"] = fr.groupby("second")["_cf"].mean()
    if norm == "calibration":
        fr["_cz"] = (fr[ear] < mu - 2 * sd).astype(float)
        out["closed_frac_z2"] = fr.groupby("second")["_cz"].mean()

    secs = np.arange(0, int(fr["second"].max()) + 1)
    out = out.reindex(secs).ffill().bfill()
    out.index.name = "second"

    man = man.drop_duplicates("second", keep="last").set_index("second")
    extra = set(man.index) - set(secs)
    if extra:
        print(f"[!] {sid}: {len(extra)} detik di file manual tidak ada di fitur (diabaikan)")
    lab = map_labels(man["label"].reindex(secs).fillna("nan"), cfg)

    ef = {s: grp.to_numpy(dtype=np.float32) for s, grp in fr.groupby("second")[ear]}
    df = out.reset_index()
    df.insert(0, "subject", sid)
    df["label"] = lab
    df["_ear_frames"] = [ef.get(s, np.array([], dtype=np.float32)) for s in df["second"]]
    return df, {"ear_mu": mu, "ear_sd": sd, "calib_s": calib_s}


def load_all(cfg, norm="none", subs=None):
    subs = subs or find_subjects(cfg)
    dfs, calib = [], {}
    for s in subs:
        d, cal = load_subject(s, cfg, norm)
        dfs.append(d)
        calib[d["subject"].iat[0]] = cal
    return pd.concat(dfs, ignore_index=True), calib


def feature_columns(data):
    return [c for c in data.select_dtypes("number").columns if c not in NON_FEATURE]


# ------------------------------------------------------------------ windowing
def make_windows(data, feat_cols, size, calib):
    """Satu sampel per detik berlabel (label >= 0). Konteks = `size` detik terakhir (kausal).
    Return X (N,size,F), y, groups, E (N,maxF) frame EAR detik target (NaN-padded), MU, SD."""
    X, y, g, E, MU, SD = [], [], [], [], [], []
    for sid, d in data.groupby("subject", sort=True):
        d = d.sort_values("second").reset_index(drop=True)
        arr = d[feat_cols].to_numpy(dtype=np.float32)
        lab = d["label"].to_numpy()
        ef = d["_ear_frames"].tolist()
        arrp = np.concatenate([np.repeat(arr[:1], size - 1, axis=0), arr])
        for i in np.flatnonzero(lab >= 0):
            X.append(arrp[i:i + size])
            y.append(int(lab[i]))
            g.append(sid)
            E.append(ef[i])
            MU.append(calib[sid]["ear_mu"])
            SD.append(calib[sid]["ear_sd"])
    emax = max(1, max(len(e) for e in E))
    Em = np.full((len(E), emax), np.nan, dtype=np.float32)
    for i, e in enumerate(E):
        Em[i, :len(e)] = e
    return (np.stack(X), np.array(y), np.array(g), Em,
            np.array(MU, dtype=np.float32), np.array(SD, dtype=np.float32))


def window_stats(X):
    """Fitur statistik per window untuk model klasik: (N,size,F) -> (N, F*7)."""
    mean, std = X.mean(1), X.std(1)
    mn, mx = X.min(1), X.max(1)
    slope = (X[:, -1] - X[:, 0]) / max(X.shape[1] - 1, 1)
    q25, q75 = np.percentile(X, 25, axis=1), np.percentile(X, 75, axis=1)
    return np.concatenate([mean, std, mn, mx, slope, q25, q75], axis=1)
