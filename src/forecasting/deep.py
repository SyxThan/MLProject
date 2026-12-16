"""Deep-learning forecasters (PyTorch): global LSTM and TCN, direct 7-day output.

Same information set as the tree models, so the comparison is fair:
  * history window y[t0-L+1 .. t0] / scale   (scale = mean y[t0-27 .. t0], as in features.py)
  * observed-flag and weekday (sin/cos) of every history day
  * calendar features of the 7 TARGET days (known in advance)
  * ATM embedding
Output: 7 normalised values (h = 1..7). The networks predict a correction on top of a
seasonal baseline (mean of the last 4 same-weekday values), which stabilises training.
Every input value has date <= t0 (tests/test_deep.py).
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

LOOKBACK = 56
H = 7
FUT_COLS = ["dom_scaled", "month_sin", "month_cos", "is_holiday_gb", "days_to_holiday",
            "days_from_holiday", "days_to_christmas", "days_since_christmas"]


# ----------------------------------------------------------------------------- windows
@dataclass
class Windows:
    hist: np.ndarray      # (n, L, 4)   y_norm, observed, dow_sin, dow_cos
    fut: np.ndarray       # (n, 7, 15)  7 weekday one-hot + 8 calendar features
    atm: np.ndarray       # (n,)        ATM index (embedding)
    y: np.ndarray         # (n, 7)      normalised target (nan beyond data)
    mask: np.ndarray      # (n, 7)      1 where the target was observed
    scale: np.ndarray     # (n,)
    atm_idx: np.ndarray   # (n,)
    origin_idx: np.ndarray  # (n,)

    def __len__(self):
        return len(self.atm)


def _future_calendar(cal: pd.DataFrame, dates: pd.DatetimeIndex) -> np.ndarray:
    """(n_dates, 15) calendar matrix for arbitrary dates (calendar must cover them)."""
    c = cal.set_index("date").reindex(dates)
    if c.isna().any().any():
        raise ValueError("calendar does not cover all target dates")
    dow = np.eye(7)[c["day_of_week"].to_numpy(int)]
    m = c["month"].to_numpy(float)
    feats = np.column_stack([
        c["day_of_month"].to_numpy(float) / 31.0,
        np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12),
        c["is_holiday_gb"].to_numpy(float),
        c["days_to_holiday"].to_numpy(float) / 30.0, c["days_from_holiday"].to_numpy(float) / 30.0,
        c["days_to_christmas"].to_numpy(float) / 30.0, c["days_since_christmas"].to_numpy(float) / 30.0,
    ])
    return np.concatenate([dow, feats], axis=1).astype(np.float32)


def make_windows(Y: np.ndarray, obs: np.ndarray, dates: pd.DatetimeIndex, cal: pd.DataFrame,
                 atm_idx: np.ndarray, origin_idx: np.ndarray, lookback: int = LOOKBACK) -> Windows:
    atm_idx, origin_idx = np.asarray(atm_idx), np.asarray(origin_idx)
    if origin_idx.min() < max(lookback, 28) - 1:
        raise ValueError("origin has too little history")
    T = Y.shape[1]
    off = np.arange(-lookback + 1, 1)
    hidx = origin_idx[:, None] + off[None, :]                      # (n, L)  all <= t0
    yh = Y[atm_idx[:, None], hidx]
    s_idx = origin_idx[:, None] + np.arange(-27, 1)[None, :]
    scale = Y[atm_idx[:, None], s_idx].mean(axis=1)
    scale = np.where(scale > 0, scale, 1.0)
    dow_h = dates[hidx.ravel()].dayofweek.to_numpy().reshape(hidx.shape)
    hist = np.stack([yh / scale[:, None], obs[atm_idx[:, None], hidx].astype(float),
                     np.sin(2 * np.pi * dow_h / 7), np.cos(2 * np.pi * dow_h / 7)], axis=-1)
    tidx = origin_idx[:, None] + np.arange(1, H + 1)[None, :]       # targets
    tdates = dates[0] + pd.to_timedelta(tidx.ravel(), unit="D")
    fut = _future_calendar(cal, pd.DatetimeIndex(tdates)).reshape(len(atm_idx), H, -1)
    inside = tidx < T
    safe = np.where(inside, tidx, 0)
    y = np.where(inside, Y[atm_idx[:, None], safe] / scale[:, None], np.nan)
    mask = (inside & obs[atm_idx[:, None], safe]).astype(np.float32)
    return Windows(hist.astype(np.float32), fut, atm_idx.astype(np.int64), y.astype(np.float32),
                   mask, scale.astype(np.float32), atm_idx, origin_idx)


def windows_for_frame(panel, X: pd.DataFrame) -> tuple[Windows, pd.DataFrame]:
    """One window per (atm, origin) pair present in a feature frame X."""
    pairs = X[["atm_idx", "origin_idx"]].drop_duplicates().reset_index(drop=True)
    w = make_windows(panel.Y, panel.obs, panel.dates, panel.cal,
                     pairs["atm_idx"].to_numpy(), pairs["origin_idx"].to_numpy())
    return w, pairs


def predictions_to_frame(X: pd.DataFrame, pairs: pd.DataFrame, pred: np.ndarray) -> np.ndarray:
    """Map (n_pairs, 7) predictions (NN5 units) back to the rows of X."""
    key = pd.MultiIndex.from_frame(pairs)
    pos = key.get_indexer(pd.MultiIndex.from_frame(X[["atm_idx", "origin_idx"]]))
    return pred[pos, X["horizon"].to_numpy() - 1]


# ----------------------------------------------------------------------------- networks
def _torch():
    import torch
    return torch


def build_model(kind: str, n_atm: int, hidden: int = 64, dropout: float = 0.1):
    torch = _torch()
    nn = torch.nn

    class Head(nn.Module):
        def __init__(self, enc_dim):
            super().__init__()
            self.emb = nn.Embedding(n_atm, 8)
            self.mlp = nn.Sequential(nn.Linear(enc_dim + 8 + H * 15, 128), nn.ReLU(),
                                     nn.Dropout(dropout), nn.Linear(128, H))

        def forward(self, z, atm, fut, hist):
            base = hist[:, :, 0].reshape(hist.shape[0], LOOKBACK // 7, 7)[:, -4:, :].mean(1)
            x = torch.cat([z, self.emb(atm), fut.flatten(1)], dim=1)
            return base + self.mlp(x)          # seasonal baseline + learned correction

    class LSTMNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.LSTM(4, hidden, num_layers=2, batch_first=True, dropout=dropout)
            self.head = Head(hidden)

        def forward(self, hist, fut, atm):
            out, _ = self.rnn(hist)
            return self.head(out[:, -1], atm, fut, hist)

    class CausalBlock(nn.Module):
        def __init__(self, c_in, c_out, dilation):
            super().__init__()
            self.pad = 2 * dilation
            self.conv1 = nn.Conv1d(c_in, c_out, 3, dilation=dilation)
            self.conv2 = nn.Conv1d(c_out, c_out, 3, dilation=dilation)
            self.drop = nn.Dropout(dropout)
            self.res = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

        def forward(self, x):
            f = nn.functional
            y = self.drop(f.relu(self.conv1(f.pad(x, (self.pad, 0)))))   # left pad = causal
            y = self.drop(f.relu(self.conv2(f.pad(y, (self.pad, 0)))))
            return f.relu(y + self.res(x))

    class TCNNet(nn.Module):
        def __init__(self, channels: int = 32):
            super().__init__()
            layers, c = [], 4
            for d in (1, 2, 4, 8, 16):                  # receptive field 1 + 2*2*31 = 125 > 56
                layers.append(CausalBlock(c, channels, d))
                c = channels
            self.tcn = nn.Sequential(*layers)
            self.head = Head(channels)

        def forward(self, hist, fut, atm):
            z = self.tcn(hist.transpose(1, 2))[:, :, -1]
            return self.head(z, atm, fut, hist)

    return {"lstm": LSTMNet, "tcn": TCNNet}[kind]()


# ----------------------------------------------------------------------------- training
def _tensors(w: Windows, device):
    torch = _torch()
    y = np.nan_to_num(w.y, nan=0.0)
    return [torch.tensor(a, device=device) for a in (w.hist, w.fut, w.atm, y, w.mask)]


def _masked_l1(pred, y, mask):
    return (pred - y).abs().mul(mask).sum() / mask.sum().clamp(min=1.0)


def train_net(kind: str, n_atm: int, train: Windows, val: Windows | None = None, *,
              epochs: int = 80, patience: int = 10, lr: float = 1e-3, batch: int = 512,
              weight_decay: float = 1e-4, seed: int = 42, device: str | None = None,
              hidden: int = 64, verbose: bool = False,
              lr_schedule: list[float] | None = None) -> tuple[object, dict]:
    """Masked-L1 training (L1 on y/scale ~ WAPE). With `val`: early stopping, returns the best
    weights and best epoch. Without: trains exactly `epochs` epochs (final refit)."""
    torch = _torch()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(kind, n_atm, hidden=hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    tr = _tensors(train, device)
    va = _tensors(val, device) if val is not None else None
    n = len(train)
    g = torch.Generator(device="cpu").manual_seed(seed)
    hist = {"train": [], "val": [], "lr": []}
    best, best_ep, best_state, bad = math.inf, 0, None, 0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        if lr_schedule is not None:            # refit: replay the early-stopped run's LR path
            for gp in opt.param_groups:
                gp["lr"] = lr_schedule[min(ep, len(lr_schedule)) - 1]
        hist["lr"].append(opt.param_groups[0]["lr"])
        model.train()
        perm = torch.randperm(n, generator=g)
        tot = 0.0
        for i in range(0, n, batch):
            b = perm[i:i + batch].to(device)
            loss = _masked_l1(model(tr[0][b], tr[1][b], tr[2][b]), tr[3][b], tr[4][b])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
        hist["train"].append(tot / n)
        if va is not None:
            model.eval()
            with torch.no_grad():
                vl = _masked_l1(model(va[0], va[1], va[2]), va[3], va[4]).item()
            hist["val"].append(vl)
            sched.step(vl)
            if vl < best - 1e-5:
                best, best_ep, bad = vl, ep, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= patience:
                    break
        if verbose and ep % 10 == 0:
            print(f"  {kind} ep {ep} train {hist['train'][-1]:.4f}"
                  + (f" val {hist['val'][-1]:.4f}" if va is not None else ""))
    if best_state is not None:
        model.load_state_dict(best_state)
    info = {"best_epoch": best_ep if va is not None else epochs, "best_val_l1": best,
            "epochs_run": len(hist["train"]), "sec": time.time() - t0, "history": hist,
            "device": device}
    return model, info


def predict_net(model, w: Windows, batch: int = 4096) -> np.ndarray:
    """(n, 7) forecasts in NN5 units (clipped at 0)."""
    torch = _torch()
    device = next(model.parameters()).device
    t = _tensors(w, device)
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(w), batch):
            out.append(model(t[0][i:i + batch], t[1][i:i + batch], t[2][i:i + batch]).cpu().numpy())
    return np.clip(np.concatenate(out), 0, None) * w.scale[:, None]


class DeepEnsemble:
    """Average of `n_seeds` networks trained with different seeds (reduces seed variance)."""

    def __init__(self, kind: str, n_atm: int, n_seeds: int = 3, seed: int = 42, **train_kw):
        self.kind, self.n_atm, self.n_seeds, self.seed, self.kw = kind, n_atm, n_seeds, seed, train_kw
        self.models, self.infos = [], []

    def fit(self, train: Windows, val: Windows | None = None,
            refit_from: "DeepEnsemble | None" = None) -> "DeepEnsemble":
        """refit_from: an early-stopped ensemble; seed k is retrained (no validation) for
        that seed's best epoch, replaying its learning-rate schedule."""
        for k in range(self.n_seeds):
            kw = dict(self.kw)
            if refit_from is not None:
                ref = refit_from.infos[k]
                kw["epochs"] = max(1, ref["best_epoch"])
                kw["lr_schedule"] = ref["history"]["lr"][:kw["epochs"]]
            m, info = train_net(self.kind, self.n_atm, train, val, seed=self.seed + k, **kw)
            self.models.append(m)
            self.infos.append(info)
        return self

    def predict(self, w: Windows) -> np.ndarray:
        return np.mean([predict_net(m, w) for m in self.models], axis=0)
