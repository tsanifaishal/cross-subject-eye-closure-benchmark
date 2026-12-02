"""Tiga keluarga model: threshold, ML klasik, deep learning."""
import numpy as np
from sklearn.metrics import f1_score


# ---------------------------------------------------------------- Threshold
def _frac_below(E, thr):
    """Proporsi frame dalam satu detik dengan EAR < thr. E: (N, maxF) NaN-padded."""
    valid = ~np.isnan(E)
    return ((E < thr[:, None]) & valid).sum(1) / np.maximum(valid.sum(1), 1)


class ThresholdModel:
    """Satu detik = eyes_closed jika proporsi frame ber-EAR di bawah ambang >= p.

    kind:
      fixed        : ambang EAR tetap (0.21)
      global       : ambang EAR global, dioptimalkan pada subjek training
      k2           : ambang adaptif mu - 2*sd dari 15 s kalibrasi (aturan pembuat label otomatis)
      k_tuned      : mu - k*sd, k dioptimalkan pada subjek training
      alpha_tuned  : alpha*mu, alpha dioptimalkan pada subjek training
    """
    P_GRID = (0.3, 0.5, 0.7)
    DEFAULT = {"fixed": 0.21, "global": 0.21, "k2": 2.0, "k_tuned": 2.0, "alpha_tuned": 0.75}
    GRID = {"global": np.arange(0.10, 0.341, 0.01),
            "k_tuned": np.arange(0.5, 4.01, 0.25),
            "alpha_tuned": np.arange(0.40, 0.951, 0.05)}

    def __init__(self, kind):
        self.kind, self.param, self.p = kind, self.DEFAULT[kind], 0.5

    def _thr(self, mu, sd, a):
        if self.kind in ("fixed", "global"):
            return np.full(len(mu), a, dtype=np.float32)
        if self.kind in ("k2", "k_tuned"):
            return mu - a * sd
        return a * mu

    def fit(self, E, y, mu, sd):
        if self.kind not in self.GRID:
            return self
        best = (-1.0, self.param, self.p)
        for a in self.GRID[self.kind]:
            fr = _frac_below(E, self._thr(mu, sd, a))
            for p in self.P_GRID:
                f = f1_score(y, (fr >= p).astype(int), zero_division=0)
                if f > best[0]:
                    best = (f, a, p)
        _, self.param, self.p = best
        return self

    def predict_proba(self, E, mu, sd):  # skor 0..1 (proporsi frame tertutup), untuk AUC
        return _frac_below(E, self._thr(mu, sd, self.param))

    def predict(self, E, mu, sd):
        return (self.predict_proba(E, mu, sd) >= self.p).astype(int)


THRESHOLD_KINDS = {"fixed_ear": "fixed", "global_ear_opt": "global", "adaptive_k2": "k2",
                   "adaptive_k_tuned": "k_tuned", "adaptive_alpha_tuned": "alpha_tuned"}


def make_threshold(name):
    return ThresholdModel(THRESHOLD_KINDS[name])


# --------------------------------------------------------------- ML klasik
def make_ml(name, seed=42):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    if name == "logreg":
        m = LogisticRegression(max_iter=2000, class_weight="balanced")
    elif name == "svm_rbf":
        m = SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=seed)  # AUC dari decision_function
    elif name == "random_forest":
        return RandomForestClassifier(300, class_weight="balanced", n_jobs=1, random_state=seed)
    elif name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, random_state=seed,
                             eval_metric="logloss", n_jobs=1)
    elif name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=300, learning_rate=0.05, class_weight="balanced",
                              random_state=seed, verbose=-1, n_jobs=1)
    elif name == "mlp":
        m = MLPClassifier((64, 32), max_iter=500, early_stopping=True, random_state=seed)
    else:
        raise ValueError(name)
    return make_pipeline(StandardScaler(), m)


# ------------------------------------------------------------ Deep learning
def build_dl(name, n_feat, seq_len):
    import torch.nn as nn

    class CNN1D(nn.Module):
        def __init__(s):
            super().__init__()
            s.net = nn.Sequential(
                nn.Conv1d(n_feat, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
                nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
                nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1))

        def forward(s, x):
            return s.net(x.transpose(1, 2)).squeeze(-1)

    class RNN(nn.Module):
        def __init__(s, cell):
            super().__init__()
            s.rnn = cell(n_feat, 64, batch_first=True)
            s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, 1))

        def forward(s, x):
            o, _ = s.rnn(x)
            return s.head(o[:, -1]).squeeze(-1)

    class TCN(nn.Module):
        def __init__(s):
            super().__init__()
            layers, ch = [], n_feat
            for d in (1, 2, 4):
                layers += [nn.Conv1d(ch, 32, 3, padding=d, dilation=d), nn.ReLU(), nn.Dropout(0.2)]
                ch = 32
            s.net = nn.Sequential(*layers)
            s.head = nn.Linear(32, 1)

        def forward(s, x):
            return s.head(s.net(x.transpose(1, 2)).mean(-1)).squeeze(-1)

    class CNNLSTM(nn.Module):
        def __init__(s):
            super().__init__()
            s.conv = nn.Sequential(nn.Conv1d(n_feat, 32, 3, padding=1), nn.ReLU())
            s.lstm = nn.LSTM(32, 64, batch_first=True)
            s.head = nn.Linear(64, 1)

        def forward(s, x):
            h = s.conv(x.transpose(1, 2)).transpose(1, 2)
            o, _ = s.lstm(h)
            return s.head(o[:, -1]).squeeze(-1)

    return {"cnn1d": CNN1D, "lstm": lambda: RNN(nn.LSTM), "gru": lambda: RNN(nn.GRU),
            "tcn": TCN, "cnn_lstm": CNNLSTM}[name]()


class DLWrapper:
    """Interface sklearn-like untuk model PyTorch (normalisasi dari data train)."""
    def __init__(self, name, n_feat, seq_len, epochs=60, bs=64, lr=1e-3, patience=8, seed=42):
        self.name, self.nf, self.sl = name, n_feat, seq_len
        self.epochs, self.bs, self.lr, self.pat, self.seed = epochs, bs, lr, patience, seed

    def fit(self, X, y, Xv, yv):
        import torch
        import torch.nn as nn
        torch.manual_seed(self.seed)
        self.mu, self.sd = X.mean((0, 1)), X.std((0, 1)) + 1e-6
        f = lambda a: torch.tensor((a - self.mu) / self.sd, dtype=torch.float32)
        Xt, yt, Xvt, yvt = f(X), torch.tensor(y, dtype=torch.float32), f(Xv), torch.tensor(yv, dtype=torch.float32)
        self.dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_dl(self.name, self.nf, self.sl).to(self.dev)
        pos = min(max(float(yt.mean()), 1e-3), 1 - 1e-3)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, dtype=torch.float32).to(self.dev))
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        best, best_state, bad = 1e9, None, 0
        for _ in range(self.epochs):
            self.model.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), self.bs):
                idx = perm[i:i + self.bs]
                if len(idx) < 2:  # BatchNorm butuh >1 sampel
                    continue
                opt.zero_grad()
                loss = loss_fn(self.model(Xt[idx].to(self.dev)), yt[idx].to(self.dev))
                loss.backward()
                opt.step()
            self.model.eval()
            with torch.no_grad():
                vl = loss_fn(self.model(Xvt.to(self.dev)), yvt.to(self.dev)).item()
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                bad += 1
                if bad >= self.pat:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        import torch
        self.model.eval()
        with torch.no_grad():
            x = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32).to(self.dev)
            return torch.sigmoid(self.model(x)).cpu().numpy()

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
