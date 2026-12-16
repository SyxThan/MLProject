"""Deep-learning windows: no look-ahead, correct seasonal baseline alignment, trainable."""
import numpy as np
import pandas as pd
import pytest

from src.data.prepare import calendar_frame
from src.forecasting.deep import LOOKBACK, make_windows

N, T = 3, 160
DATES = pd.date_range("2000-01-03", periods=T)
CAL = calendar_frame(str(DATES[0].date()), str((DATES[-1] + pd.Timedelta(days=14)).date()))
OBS = np.ones((N, T), dtype=bool)


def _w(Y, origins):
    a = np.repeat(np.arange(N), len(origins))
    o = np.tile(origins, N)
    return make_windows(Y, OBS, DATES, CAL, a, o)


def test_inputs_use_only_data_up_to_origin():
    rng = np.random.default_rng(0)
    Y = rng.gamma(5, 4, size=(N, T))
    origins = np.array([60, 90, 120])
    a = _w(Y, origins)
    for t0 in origins:
        Y2 = Y.copy()
        Y2[:, t0 + 1:] *= 50.0                         # wildly different future
        b = _w(Y2, np.array([t0]))
        sel = a.origin_idx == t0
        np.testing.assert_allclose(a.hist[sel], b.hist)
        np.testing.assert_allclose(a.fut[sel], b.fut)
        np.testing.assert_allclose(a.scale[sel], b.scale)
        assert not np.allclose(a.y[sel], b.y)          # targets do see the change


def test_history_window_ends_at_origin():
    Y = np.tile(np.arange(T, dtype=float) + 1, (N, 1))   # y[t] = t + 1
    w = _w(Y, np.array([100]))
    last = w.hist[:, -1, 0] * w.scale
    first = w.hist[:, 0, 0] * w.scale
    np.testing.assert_allclose(last, 101.0)              # day t0 = 100
    np.testing.assert_allclose(first, 101.0 - LOOKBACK + 1)


def test_seasonal_baseline_matches_same_weekday():
    torch = pytest.importorskip("torch")
    from src.forecasting.deep import build_model
    Y = np.tile(np.arange(T, dtype=float) + 1, (N, 1))
    w = _w(Y, np.array([100]))
    m = build_model("lstm", N)
    for p in m.head.mlp[-1].parameters():               # zero the correction -> baseline only
        torch.nn.init.zeros_(p)
    with torch.no_grad():
        out = m(torch.tensor(w.hist), torch.tensor(w.fut), torch.tensor(w.atm)).numpy() * w.scale[:, None]
    # target t0+h: mean of y[t0+h-7k], k=1..4  ->  (t0+h+1) - 17.5
    expect = np.array([100 + h + 1 - 17.5 for h in range(1, 8)])
    np.testing.assert_allclose(out[0], expect, rtol=1e-5)


@pytest.mark.parametrize("kind", ["lstm", "tcn"])
def test_networks_train_and_predict(kind):
    pytest.importorskip("torch")
    from src.forecasting.deep import predict_net, train_net
    rng = np.random.default_rng(1)
    base = 20 + 10 * np.sin(2 * np.pi * np.arange(T) / 7)
    Y = base[None, :] * rng.uniform(0.8, 1.2, size=(N, 1)) + rng.normal(0, 1, size=(N, T))
    w = _w(Y, np.arange(60, 140))
    model, info = train_net(kind, N, w, w, epochs=6, patience=10, batch=64, device="cpu")
    assert info["history"]["train"][-1] < info["history"]["train"][0]
    pred = predict_net(model, w)
    assert pred.shape == (len(w), 7) and np.isfinite(pred).all() and (pred >= 0).all()
