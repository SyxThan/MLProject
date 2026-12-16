"""EDA figures and tables. Statistics use the `analysis` window only (train+validation),
so nothing about the backtest / simulation periods informs design choices."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.tsa.seasonal import STL

SPLIT_COLORS = {"train": "#e8eef7", "validation": "#fdf0d5",
                "test_backtest": "#e3f1e3", "simulation_holdout": "#f6e1e1"}
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def add_normalised(df: pd.DataFrame) -> pd.DataFrame:
    """y_norm = y / series mean over the analysis window (scale-free comparisons)."""
    m = df.groupby("atm_id")["y"].transform("mean")
    return df.assign(y_norm=df["y"] / m)


def fig_network_total(full: pd.DataFrame, splits: dict, path: Path) -> Path:
    tot = full.groupby("date").agg(y=("y", "sum"), n_imp=("is_imputed", "sum"))
    fig, ax = plt.subplots(figsize=(13, 4))
    for name, s in splits.items():
        ax.axvspan(pd.Timestamp(s["start"]), pd.Timestamp(s["end"]),
                   color=SPLIT_COLORS[name], label=name, zorder=0)
    ax.plot(tot.index, tot["y"], lw=0.7, color="#33507a", label="daily total (111 ATM)")
    ax.plot(tot.index, tot["y"].rolling(28, center=True).mean(), lw=1.8,
            color="#c0392b", label="28-day centred mean")
    ax.set(title="1. Network total daily withdrawals (NN5 units, past-only imputed)",
           ylabel="sum of y")
    ax.legend(ncol=6, fontsize=8, loc="upper left")
    return _save(fig, path)


def fig_day_of_week(ana: pd.DataFrame, path: Path) -> tuple[Path, pd.DataFrame]:
    d = ana.assign(dow=ana["date"].dt.dayofweek)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=d, x="dow", y="y_norm", showfliers=False, color="#9db4d6", ax=ax)
    ax.set_xticks(range(7), DOW)
    ax.axhline(1, ls="--", c="grey", lw=0.8)
    ax.set(title="2. Day-of-week profile (y / ATM mean), analysis window",
           xlabel="", ylabel="normalised demand")
    tab = d.groupby("dow")["y_norm"].agg(["mean", "median", "std"]).round(3)
    tab.index = DOW
    return _save(fig, path), tab


def fig_day_of_month(ana: pd.DataFrame, path: Path) -> tuple[Path, pd.DataFrame]:
    d = ana.assign(dom=ana["date"].dt.day)
    tab = d.groupby("dom")["y_norm"].agg(["mean", "sem"])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(tab.index, tab["mean"], yerr=1.96 * tab["sem"], color="#9db4d6", capsize=2)
    ax.axhline(1, ls="--", c="grey", lw=0.8)
    ax.set(title="3. Day-of-month profile (mean ± 95% CI of y / ATM mean)",
           xlabel="day of month", ylabel="normalised demand", ylim=(0.6, None))
    return _save(fig, path), tab.round(3)


def fig_atm_variability(stats: pd.DataFrame, network_ids, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    is_net = stats["atm_id"].isin(network_ids)
    ax.scatter(stats.loc[~is_net, "mean"], stats.loc[~is_net, "cv"], s=18,
               color="#b0b0b0", label="other NN5 series")
    ax.scatter(stats.loc[is_net, "mean"], stats.loc[is_net, "cv"], s=40,
               color="#c0392b", label=f"network ATM (n={is_net.sum()})")
    for q in stats["cv"].quantile([0.25, 0.5, 0.75]):
        ax.axhline(q, ls=":", c="grey", lw=0.8)
    ax.set(title="4. Level vs volatility per ATM (train window); dotted = CV quartiles",
           xlabel="mean daily withdrawal (NN5 units)", ylabel="coefficient of variation")
    ax.legend()
    return _save(fig, path)


def fig_correlation(ana: pd.DataFrame, network_ids, path: Path) -> tuple[Path, pd.DataFrame]:
    wide = ana[ana["atm_id"].isin(network_ids)].pivot(index="date", columns="atm_id", values="y")
    wide = wide[list(network_ids)]
    corr_raw = wide.corr()
    # weekly-differenced series remove the shared day-of-week pattern
    corr_d7 = wide.diff(7).corr()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for ax, c, t in [(axes[0], corr_raw, "raw daily"), (axes[1], corr_d7, "after lag-7 differencing")]:
        sns.heatmap(c, vmin=-1, vmax=1, cmap="RdBu_r", ax=ax, square=True,
                    cbar_kws={"shrink": 0.7}, xticklabels=True, yticklabels=True)
        ax.set(title=f"5. Correlation between network ATMs — {t}", xlabel="", ylabel="")
        ax.tick_params(labelsize=7)
    off = lambda c: c.where(~np.eye(len(c), dtype=bool)).stack()
    summ = pd.DataFrame({"raw": off(corr_raw).describe(), "diff7": off(corr_d7).describe()}).round(3)
    return _save(fig, path), summ


def fig_decomposition(ana: pd.DataFrame, path: Path) -> tuple[Path, pd.DataFrame]:
    tot = ana.groupby("date")["y"].sum().asfreq("D")
    res = STL(tot, period=7, robust=True).fit()
    fig = res.plot()
    fig.set_size_inches(12, 7)
    fig.suptitle("6. STL decomposition (period 7) of network total, analysis window", y=1.0)
    var = np.var
    strength = pd.DataFrame({
        "weekly_seasonal_strength": [max(0, 1 - var(res.resid) / var(res.seasonal + res.resid))],
        "trend_strength": [max(0, 1 - var(res.resid) / var(res.trend + res.resid))],
    }).round(3)
    return _save(fig, path), strength


def fig_missing_pattern(full: pd.DataFrame, path: Path) -> Path:
    code = np.where(full["y_raw"].isna(), 2, np.where(full["y_raw"].eq(0), 1, 0))
    m = full.assign(code=code).pivot(index="atm_id", columns="date", values="code")
    m = m.loc[sorted(m.index, key=lambda s: int(s[1:]))]
    fig, ax = plt.subplots(figsize=(13, 5))
    cmap = matplotlib.colors.ListedColormap(["#f4f4f4", "#e67e22", "#2c3e50"])
    ax.imshow(m.to_numpy(), aspect="auto", cmap=cmap, interpolation="nearest", vmin=0, vmax=2)
    ticks = np.arange(0, m.shape[1], 91)
    ax.set_xticks(ticks, [str(m.columns[i].date()) for i in ticks], fontsize=8)
    ax.set_yticks([])
    ax.set(title="A1. Missing ('?', dark) and exact zeros (orange) — 111 ATM × 791 days",
           ylabel="ATM")
    return _save(fig, path)


def holiday_effect(ana: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Demand relative to the same ATM's same-weekday mean (removes weekday confounding)."""
    d = ana.merge(cal[["date", "is_holiday_gb", "days_to_holiday", "days_from_holiday"]], on="date")
    d["dow"] = d["date"].dt.dayofweek
    d["y_norm"] = d["y"] / d.groupby(["atm_id", "dow"])["y"].transform("mean")
    grp = np.select(
        [d["is_holiday_gb"].eq(1), d["days_to_holiday"].between(1, 2),
         d["days_from_holiday"].between(1, 2)],
        ["holiday", "1-2 days before", "1-2 days after"], "other")
    return (d.assign(group=grp).groupby("group")["y_norm"]
            .agg(["mean", "count"]).round(3).sort_values("mean"))
