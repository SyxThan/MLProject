"""Cells of notebook 04a/04b (allocation, scheduling, simulation). Imported by build_notebooks.py."""

INTRO = ("Dữ liệu vận hành (sức chứa, tồn đầu, thời gian phục vụ, chi phí) là **mô phỏng** từ "
         "`config/simulation.yaml`; nhu cầu thật lấy từ NN5 (× `scale_factor`) trên `simulation_holdout`. "
         "Dự báo lấy từ notebook 03 (`forecasts_holdout.parquet`, origin hằng ngày, model chưa từng thấy giai đoạn này).\n\n"
         "| Mã | Chính sách |\n|---|---|\n| P1 | Chia đều ngân sách, tiếp quỹ luân phiên 3 ngày |\n"
         "| P2 | Trung bình lịch sử cùng thứ + ROP (z, cover tinh chỉnh trên giai đoạn kiểm tra) |\n"
         "| P3 | XGBoost (P50) + ROP (z, cover tinh chỉnh) |\n| P2d, P3d | Như P2, P3 nhưng ROP mặc định z = 1.645, cover 4 (đối chiếu) |\n"
         "| P4 | XGBoost + kịch bản residual (phân vị tích lũy) + MILP rolling horizon — **đề xuất** |\n"
         "| P* | MILP rolling với thông tin hoàn hảo (nhu cầu thật) |\n\n"
         "**Kaggle:** thêm output của notebook 03 làm input (hoặc chạy cùng session); bật Internet để cài `highspy`. "
         "Notebook 04 được tách đôi (04a / 04b) để mỗi notebook chạy < 2 giờ trên 4 CPU.")


def make_nb04a(SETUP: str, LOAD: str, SUMMARY: str) -> list:
    return [
        ("md", "# 04a — Allocation (Module 2) & main policy experiment\n" + INTRO),
        ("code", SETUP), ("code", CELL_DEPS), ("code", LOAD), ("code", CELL_TESTS),
        ("md", "## 1. Inputs: network, forecasts, residual blocks, simulated operations"),
        ("code", CELL_INPUTS),
        ("md", MD_TUNE), ("code", CELL_TUNE),
        ("md", "### P4: kiểm tra `service_quantile` trên cùng cửa sổ (không dùng holdout)"), ("code", CELL_Q_CHECK),
        ("md", "## 2. Module 2 — single-period allocation (first holdout day)\n"
               "Nhu cầu đưa vào = P90 của **nhu cầu tích lũy 3 ngày** (từ kịch bản residual), không phải tổng 3 P90 ngày."),
        ("code", CELL_ALLOC), ("code", CELL_SWEEP),
        ("md", "## 3. Scenario contexts\nS2/S3 thay đổi nhu cầu thật trong holdout; dự báo được **chạy lại** bằng model M3 "
               "đã đóng băng trên lịch sử đã thay đổi (model chỉ phản ứng qua dữ liệu quá khứ)."),
        ("code", CELL_CTX),
        ("md", "## 4. Main experiment: 6 scenarios × 7 policies × 5 seeds\n"
               "P2/P3 dùng (z, cover) đã tinh chỉnh ở mục 1b; P2d/P3d là ROP mặc định (z = 1.645, cover 4) để đối chiếu."),
        ("code", CELL_MAIN), ("code", CELL_MAIN_TABLES), ("code", CELL_MAIN_MEANS),
        ("md", "## 5. Figures"),
        ("code", CELL_FIG_BARS), ("code", CELL_FIG_DAILY),
        ("md", "## 6. Save artifacts"),
        ("code", CELL_SAVE_A), ("code", SUMMARY),
    ]


def make_nb04b(SETUP: str, LOAD: str, SUMMARY: str) -> list:
    return [
        ("md", "# 04b — Sensitivity, service-quantile trade-off & RQ3 (forecast → decision)\n" + INTRO),
        ("code", SETUP), ("code", CELL_DEPS), ("code", LOAD), ("code", CELL_TESTS),
        ("md", "## 1. Inputs (same as 04a) + S1 context"),
        ("code", CELL_INPUTS), ("md", MD_TUNE), ("code", CELL_TUNE), ("code", CELL_CTX_S1),
        ("md", "## 2. Sensitivity: shortage/holding ratio p/h × fixed cost f (S1)\n"
               "Ở mỗi ô (p/h, f), (z, cover) của P2 được tinh chỉnh lại trên cửa sổ tinh chỉnh với chính chi phí đó; "
               "P2d (ROP mặc định) giữ để đối chiếu."),
        ("code", CELL_SENS),
        ("md", "## 3. Trade-off: service level vs idle cash when changing `service_quantile`"),
        ("code", CELL_TRADE),
        ("md", "## 4. RQ3 — forecast quality → decision quality (P4, S1)\n"
               "Cùng policy P4, chỉ thay nguồn dự báo. WAPE đo trên holdout (mạng lưới 20, ngày có quan sát thật)."),
        ("code", CELL_RQ3),
        ("md", "## 5. Figures"),
        ("code", CELL_FIG_HEAT), ("code", CELL_FIG_TRADE),
        ("md", "## 6. Save artifacts"),
        ("code", CELL_SAVE_B), ("code", SUMMARY),
    ]


CELL_CTX_S1 = r"""
import matplotlib.pyplot as plt
PCOL = {"P1": "#9e9e9e", "P2": "#5b8bd0", "P3": "#e0a030", "P4": "#2e9a5a", "Pstar": "#7b4fa0"}
SRC = {"P1": "xgboost", "P2": "dow_mean_8w", "P3": "xgboost", "P4": "xgboost", "Pstar": "oracle"}
ctx = {"S1": {"sc": CFG["scenarios"]["S1"], "act": act_S1,
              "plans": build_plans(fh, blocks, df, NET_IDS, origins, ["dow_mean_8w", "xgboost", "oracle"], Q, CFG, levels=LEVELS)}}
"""


MD_TUNE = ("## 1b. Tinh chỉnh đường cơ sở ROP (công bằng)\n"
           "Hệ số an toàn z và số ngày phủ (cover) của P2, P3 được chọn bằng tìm kiếm lưới trên **giai đoạn kiểm tra** "
           "(dự báo ngoài mẫu theo ngày gốc hằng ngày của notebook 03, 16/12/1997 – 03/03/1998), kịch bản S1, "
           "tiêu chí chi phí trung bình nhỏ nhất. Holdout **không** được dùng.")

CELL_TUNE = r"""
from scipy.stats import norm
from src.simulation.experiment import tune_rop, tuning_window, tuning_cfg
PT = CFG["policy_tuning"]
Z_GRID = norm.ppf(PT["rop_z_quantiles"])
d_t, o_t = tuning_window(fd, CFG)
t = time.time()
res_tune, rop_tune, rop_best = tune_rop(df, fd, blocks, net, OPS, CFG, LEVELS, seeds[:PT["rop_seeds"]],
                                        Z_GRID, PT["rop_cover_days"], n_jobs=NJ)
for pol, b in rop_best.items():
    CFG["policies"][pol]["service_level_z"] = float(b["z"])
    CFG["policies"][pol]["cover_days"] = int(b["cover_days"])
dflt = (rop_tune[np.isclose(rop_tune["z"], 1.645, atol=1e-3) & rop_tune["cover_days"].eq(4)]
        .set_index("policy")["total_cost"])
rop_best_tab = pd.DataFrame(rop_best).T.drop(columns="policy").assign(default_z1645_cover4_cost=dflt)
rop_best_tab["tuning_saving_%"] = (1 - rop_best_tab["total_cost"] / rop_best_tab["default_z1645_cover4_cost"]) * 100
print(f"tuning window {d_t[0].date()} .. {d_t[-1].date()} ({len(d_t)} days) | {len(res_tune)} ROP runs in {time.time() - t:.0f}s")
display(rop_tune.pivot_table(index=["policy", "z"], columns="cover_days", values="total_cost").round(1))
rop_best_tab
"""

CELL_Q_CHECK = r"""
from joblib import Parallel, delayed
c_t = tuning_cfg(CFG, d_t)
act_t = actual_matrix(df, NET_IDS, d_t, sf)
t = time.time(); jobs = []
for q in PT["p4_quantiles"]:
    plan_t = build_plans(fd, blocks, df, NET_IDS, o_t, ["xgboost"], q, c_t, levels=LEVELS)["xgboost"]
    for s in seeds[:PT["p4_seeds"]]:
        jobs.append((make_setup(c_t, OPS[s], net, act_t, plan_t, o_t, {}), "P4", c_t,
                     {"exp": "q_tuning", "seed": s, "q": q}))
out = Parallel(n_jobs=NJ)(delayed(run_one)(st, p_, c_, m_, False) for st, p_, c_, m_ in jobs)
res_qt = pd.DataFrame([r for r, _ in out])
q_tune = (res_qt.groupby("q")[["total_cost", "service_level_%", "stockout_atm_days", "avg_idle_cash_network", "visits"]]
          .mean().round(2))
q_best = float(q_tune["total_cost"].idxmin())
print(f"{len(jobs)} MILP runs in {time.time() - t:.0f}s | best q on the tuning window = {q_best} (config uses {Q})")
q_tune
"""

CELL_DEPS = r"""
# Solver dependencies. The code uses the classic PuLP 2.x API; Kaggle images may ship PuLP >= 3
# (incompatible LpVariable API) -> pin pulp<3 BEFORE pulp is imported. Needs Internet ON.
import importlib, importlib.metadata as md, subprocess
def _major(pkg):
    try:
        return int(md.version(pkg).split(".")[0])
    except md.PackageNotFoundError:
        return None
if _major("pulp") is None or _major("pulp") >= 3:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pulp>=2.8,<3"], check=True)
if _major("highspy") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "highspy>=1.7"], check=False)
import pulp
assert int(pulp.__version__.split(".")[0]) < 3, pulp.__version__
print("pulp", pulp.__version__, "| solvers:", pulp.listSolvers(onlyAvailable=True))
"""

CELL_TESTS = r"""
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(CODE_ROOT / "tests")],
                   capture_output=True, text=True, cwd=str(CODE_ROOT))
print(r.stdout[-300:]); assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
"""

CELL_INPUTS = r"""
import joblib
if os.environ.get("ATM_SMOKE"):          # quick end-to-end check of every cell (not for results)
    CFG["n_seeds_simulation"] = 1
    CFG["scenarios"] = {k: CFG["scenarios"][k] for k in ("S1", "S3")}
    CFG["sensitivity"] = {"p_over_h": [100, 1000], "fixed_per_visit": [1.0, 4.0], "service_quantiles": [0.5, 0.9]}
    CFG["simulation"].update(rq3_sources=["seasonal_naive", "xgboost", "oracle"], rq3_seeds=1)
    CFG["optimization"]["time_limit_sec"] = 1
    CFG["policy_tuning"].update(rop_z_quantiles=[0.5, 0.95], rop_cover_days=[4, 6], rop_seeds=1,
                                p4_quantiles=[0.9], p4_seeds=1)
    print("SMOKE MODE")
from src.utils.config import find_artifact
from src.data.prepare import select_network
from src.simulation.experiment import (sim_dates, actual_matrix, apply_demand_scenario, build_plans,
                                       make_setup, load_blocks, scenario_forecasts, run_many, run_one, summarise)
from src.simulation.ops_data import generate_ops, daily_budget
net = select_network(df, CFG["network"]["n_atm"], CFG["splits"]["train"]["end"], SEED)
assert net["atm_id"].tolist() == NET_IDS
fh = pd.read_parquet(find_artifact(P, CFG["simulation"]["forecast_file"]))
fd = pd.read_parquet(find_artifact(P, CFG["simulation"]["residual_file"]))
models = joblib.load(find_artifact(P, "models_m3.pkl"))["holdout_models"]
clusters = pd.read_csv(find_artifact(P, "demand_clusters.csv"))
sf = CFG["units"]["scale_factor"]; OC = CFG["optimization"]; SIM = CFG["simulation"]
Q = OC["service_quantile"]; NJ = SIM["n_jobs"]
dates = sim_dates(CFG); origins = dates - pd.Timedelta(days=1)
assert fh["origin_date"].min() == origins[0] and fh["origin_date"].max() == origins[-1]
try:   # deep-learning forecasts from notebook 03b (optional input)
    fh = pd.concat([fh, pd.read_parquet(find_artifact(P, SIM["dl_forecast_file"]))], ignore_index=True)
    fd = pd.concat([fd, pd.read_parquet(find_artifact(P, SIM["dl_residual_file"]))], ignore_index=True)
    extra = [s for s in SIM["rq3_optional_sources"] if s in set(fh["model"])]
    SIM["rq3_sources"] = SIM["rq3_sources"][:-1] + extra + SIM["rq3_sources"][-1:]   # keep oracle last
    print("DL forecasts attached:", extra)
except FileNotFoundError:
    print("no DL forecasts (notebook 03b output not attached) -> RQ3 without DL models")
POINT_SOURCES = sorted((set(SIM["rq3_sources"]) | {"dow_mean_8w", "xgboost"}) - {"oracle"})
from src.simulation.experiment import train_levels
LEVELS = train_levels(df, CFG)        # per-ATM train mean: scale of additive residuals
blocks = load_blocks(fd, POINT_SOURCES, LEVELS)
print("residual blocks (7-day vectors):", {k: v.shape[0] for k, v in blocks.items()})
seeds = [SEED + k for k in range(CFG["n_seeds_simulation"])]
OPS = {s: generate_ops(net, CFG, s) for s in seeds}
B = daily_budget(net, CFG)
act_S1 = actual_matrix(df, NET_IDS, dates, sf)
print(f"daily budget B = {B:.0f} mVND | mean actual network demand in holdout = {act_S1.sum(0).mean():.0f} mVND/day")
OPS[SEED].round(2)
"""

CELL_ALLOC = r"""
from src.optimization.allocation import solve_allocation, check_solution
from src.simulation.demand_paths import point_matrix, planning_inputs
pl0 = planning_inputs(point_matrix(fh, "xgboost", NET_IDS, origins[:1], sf), blocks["xgboost"], Q,
                      OC["n_demand_scenarios"], SEED, level=LEVELS.reindex(NET_IDS).to_numpy() * sf)
cover = OC["allocation_cover_days"]
D_cov = pl0["D_eff"][0][:, :cover].sum(1)
o0 = OPS[SEED]; C = CFG["costs_simulated"]
args = dict(atm_ids=NET_IDS, I=o0["initial_cash_mvnd_simulated"], K=o0["capacity_mvnd_simulated"], D=D_cov,
            p=C["shortage_per_mvnd"], h=C["holding_per_mvnd_day"], f=C["fixed_per_visit"])
alloc, ainfo = solve_allocation(**args, B=B, budget_mode="new_cash")
assert check_solution(alloc, B, "new_cash") == []
print(ainfo)
alloc.sort_values("priority").round(3)
"""

CELL_SWEEP = r"""
# budget sweep: expected unmet demand and cost vs B, for both budget definitions
sweep = []
for mode in ["new_cash", "network_cash"]:
    base = 0 if mode == "new_cash" else float(o0["initial_cash_mvnd_simulated"].sum())
    for frac in [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]:
        b = base + frac * B
        sol, inf = solve_allocation(**args, B=b, budget_mode=mode)
        assert check_solution(sol, b, mode) == []
        sweep.append({"budget_mode": mode, "B": round(b), "B_frac": frac, "objective": inf["objective"],
                      "loaded": inf["budget_used"], "n_replenish": inf["n_replenish"],
                      "unmet_expected": sol["unmet_expected"].sum(),
                      "budget_marginal_value": inf["budget_marginal_value"]})
sweep = pd.DataFrame(sweep); sweep.round(3)
"""

CELL_CTX = r"""
# reproducibility: frozen models on unmodified data must reproduce notebook 03's forecasts
chk = scenario_forecasts(df, cal, clusters, models, CFG, origins)
a = chk[chk["model"] == "xgboost"].set_index(["atm_id", "origin_date", "horizon"])["mean"]
b = fh[fh["model"] == "xgboost"].set_index(["atm_id", "origin_date", "horizon"])["mean"].reindex(a.index)
print("max |recomputed - saved| xgboost forecast:", float((a - b).abs().max()))
assert np.allclose(a, b, atol=1e-6)

PLAN_SOURCES = ["dow_mean_8w", "xgboost", "oracle"]
ctx = {}
for sid, sc in CFG["scenarios"].items():
    if "demand_multiplier" in sc or "spike_multiplier" in sc:
        df_s, info = apply_demand_scenario(df, sc, NET_IDS, dates, SEED)
        fc_s = scenario_forecasts(df_s, cal, clusters, models, CFG, origins)
    else:
        df_s, info, fc_s = df, {}, fh
    act = actual_matrix(df_s, NET_IDS, dates, sf)
    ctx[sid] = {"sc": sc, "act": act, "info": info,
                "plans": build_plans(fc_s, blocks, df_s, NET_IDS, origins, PLAN_SOURCES, Q, CFG, levels=LEVELS)}
    print(sid, sc["name"], f"| mean demand {act.sum(0).mean():.0f}/day", info or "")
"""

CELL_MAIN = r"""
SRC = {"P1": "xgboost", "P2": "dow_mean_8w", "P3": "xgboost", "P4": "xgboost", "Pstar": "oracle",
       "P2d": "dow_mean_8w", "P3d": "xgboost"}
POL = list(SRC); POL_FIG = ["P1", "P2", "P3", "P4", "Pstar"]
t = time.time(); jobs = []
for sid, c in ctx.items():
    for s in seeds:
        for pol in POL:
            st = make_setup(CFG, OPS[s], net, c["act"], c["plans"][SRC[pol]], origins, c["sc"])
            jobs.append((st, pol, {"exp": "main", "scenario": sid, "seed": s, "source": SRC[pol], "q": Q},
                         sid == "S1" and s == SEED))
res_main, logs_main = run_many(jobs, CFG, NJ)
print(f"{len(jobs)} simulations in {time.time() - t:.0f}s")
"""

CELL_MAIN_TABLES = r"""
MET = ["total_cost", "service_level_%", "stockout_atm_days", "stockout_rate_%", "unmet_demand",
       "avg_idle_cash_network", "visits", "holding_cost", "shortage_cost", "fixed_cost"]
main_tab = summarise(res_main, ["scenario", "policy"], MET)
# paired savings per seed (same operations data, demand, budget)
piv = res_main.pivot_table(index=["scenario", "seed"], columns="policy", values="total_cost")
sav = pd.DataFrame({f"saving_P4_vs_{b}_%": (1 - piv["P4"] / piv[b]) * 100 for b in ["P1", "P2", "P3", "P2d", "P3d"]})
sav["gap_P4_to_oracle_%"] = (piv["P4"] / piv["Pstar"] - 1) * 100
sav["gap_P3_to_oracle_%"] = (piv["P3"] / piv["Pstar"] - 1) * 100
sav_tab = sav.groupby("scenario").agg(["mean", "std"]).round(2)
solver_tab = (res_main[res_main["policy"].isin(["P4", "Pstar"])]
              .groupby(["scenario", "policy"])[["milp_mean_sec", "milp_time_limit_share_%", "milp_mean_gap_%", "run_sec"]]
              .mean().round(2))
display(main_tab); display(sav_tab); solver_tab
"""

CELL_MAIN_MEANS = r"""
mean_tab = res_main.groupby(["scenario", "policy"])[["total_cost", "service_level_%", "avg_idle_cash_network", "visits"]].mean()
mean_tab.unstack("policy").round(1)
"""

CELL_SENS = r"""
SENS = CFG["sensitivity"]; h0 = CFG["costs_simulated"]["holding_per_mvnd_day"]
sseeds = seeds[:SIM["sensitivity_seeds"]]
import copy
from joblib import Parallel, delayed
SRC["P2d"] = "dow_mean_8w"
t = time.time(); jobs = []; rop_cell = []
for ratio in SENS["p_over_h"]:
    for fv in SENS["fixed_per_visit"]:
        ov = {"p": ratio * h0, "f": fv}
        _, _, b = tune_rop(df, fd, blocks, net, OPS, CFG, LEVELS, sseeds, Z_GRID, PT["rop_cover_days"],
                           policies={"P2": "dow_mean_8w"}, overrides=ov, n_jobs=NJ)
        cfg_c = copy.deepcopy(CFG)
        cfg_c["policies"]["P2"].update(service_level_z=float(b["P2"]["z"]), cover_days=int(b["P2"]["cover_days"]))
        rop_cell.append({"p_over_h": ratio, "f": fv, "z": b["P2"]["z"], "cover_days": b["P2"]["cover_days"]})
        for s in sseeds:
            for pol in ["P2", "P2d", "P4"]:
                st = make_setup(cfg_c, OPS[s], net, ctx["S1"]["act"], ctx["S1"]["plans"][SRC[pol]], origins, {}, ov)
                jobs.append((st, pol, cfg_c, {"exp": "sensitivity", "scenario": "S1", "seed": s, "p_over_h": ratio, "f": fv}))
out = Parallel(n_jobs=NJ)(delayed(run_one)(st, p_, c_, m_, False) for st, p_, c_, m_ in jobs)
res_sens = pd.DataFrame([r for r, _ in out])
print(f"{len(jobs)} simulations in {time.time() - t:.0f}s")
sens_rop = pd.DataFrame(rop_cell)
sp = res_sens.groupby(["p_over_h", "f", "policy"])[["total_cost", "service_level_%"]].mean().unstack("policy")
sens_saving = ((1 - sp["total_cost"]["P4"] / sp["total_cost"]["P2"]) * 100).unstack("f").round(2)
sens_saving_default = ((1 - sp["total_cost"]["P4"] / sp["total_cost"]["P2d"]) * 100).unstack("f").round(2)
display(sens_rop.pivot(index="p_over_h", columns="f", values="z").round(2))
sens_sl = sp["service_level_%"]["P4"].unstack("f").round(2)
sens_cost = sp["total_cost"]["P4"].unstack("f").round(1)
display(sens_saving); display(sens_saving_default); sens_sl
"""

CELL_TRADE = r"""
import copy
from scipy.stats import norm
from joblib import Parallel, delayed
tseeds = seeds[:SIM["tradeoff_seeds"]]
t = time.time(); jobs = []
for q in SENS["service_quantiles"]:
    plan_q = build_plans(fh, blocks, df, NET_IDS, origins, ["xgboost"], q, CFG, levels=LEVELS)["xgboost"]
    cfg_q = copy.deepcopy(CFG); cfg_q["policies"]["P3"]["service_level_z"] = float(norm.ppf(q))
    for s in tseeds:
        for pol in ["P3", "P4"]:
            st = make_setup(cfg_q, OPS[s], net, ctx["S1"]["act"], plan_q, origins, {})
            jobs.append((st, pol, cfg_q, {"exp": "tradeoff", "scenario": "S1", "seed": s, "q": q}))
out = Parallel(n_jobs=NJ)(delayed(run_one)(st, pol, c, m, False) for st, pol, c, m in jobs)
res_trade = pd.DataFrame([r for r, _ in out])
print(f"{len(jobs)} simulations in {time.time() - t:.0f}s")
trade = (res_trade.groupby(["policy", "q"])
         [["service_level_%", "avg_idle_cash_network", "total_cost", "stockout_atm_days", "visits"]].mean().round(2))
trade
"""

CELL_RQ3 = r"""
# 2x2 design: does a better POINT forecast lower cost by itself, or only through a
# narrower uncertainty model?  arm "own":    each source with its own residual blocks
#                                 arm "shared": every source with XGBoost's residual blocks
from scipy.stats import spearmanr, pearsonr
from src.forecasting.metrics import metric_table
import copy
CFG_RQ3 = copy.deepcopy(CFG); CFG_RQ3["optimization"]["time_limit_sec"] = SIM["rq3_time_limit_sec"]
rseeds = seeds[:SIM["rq3_seeds"]]
arms = {"own": build_plans(fh, blocks, df, NET_IDS, origins, SIM["rq3_sources"], Q, CFG, levels=LEVELS),
        "shared": build_plans(fh, blocks, df, NET_IDS, origins, SIM["rq3_sources"], Q, CFG, levels=LEVELS,
                              residual_source="xgboost")}
t = time.time(); jobs = []
for arm, plans_arm in arms.items():
    for src in SIM["rq3_sources"]:
        if arm == "shared" and src == "oracle":
            continue
        for s in rseeds:
            st = make_setup(CFG_RQ3, OPS[s], net, ctx["S1"]["act"], plans_arm[src], origins, {})
            jobs.append((st, "P4", {"exp": "rq3", "arm": arm, "scenario": "S1", "seed": s, "source": src}, False))
res_rq3, _ = run_many(jobs, CFG_RQ3, NJ)
print(f"{len(jobs)} simulations in {time.time() - t:.0f}s")
wape = metric_table(fh[fh["atm_id"].isin(NET_IDS)]).set_index("model")[["WAPE", "MAE"]]
wape.loc["oracle"] = [0.0, 0.0]
# width of the planning buffer: (cumulative P-q demand - cumulative point) / point, day 7
buf = {src: float(((p["D_eff"].sum(-1) - p["point"].sum(-1)) / p["point"].sum(-1)).mean() * 100)
       for src, p in arms["own"].items()}
def summarise_arm(arm):
    r = res_rq3[res_rq3["arm"] == arm]
    t_ = r.groupby("source")[["total_cost", "service_level_%", "avg_idle_cash_network", "visits",
                              "stockout_atm_days", "milp_mean_gap_%"]].agg(["mean", "std"])
    t_.columns = ["_".join(c) for c in t_.columns]
    t_ = t_.join(wape).join(pd.Series(buf, name="buffer_%")).sort_values("WAPE")
    return t_
rq3, rq3_shared = summarise_arm("own"), summarise_arm("shared")
rq3_2x2 = pd.DataFrame({"WAPE": rq3["WAPE"], "buffer_%_own": rq3["buffer_%"],
                        "cost_own": rq3["total_cost_mean"], "cost_shared": rq3_shared["total_cost_mean"]})
no_or = rq3.drop(index="oracle")
corr = {"spearman_WAPE_cost_own": spearmanr(rq3["WAPE"], rq3["total_cost_mean"]).statistic,
        "pearson_WAPE_cost_own": pearsonr(rq3["WAPE"], rq3["total_cost_mean"]).statistic,
        "spearman_WAPE_cost_own_excl_oracle": spearmanr(no_or["WAPE"], no_or["total_cost_mean"]).statistic,
        "spearman_buffer_cost_own_excl_oracle": spearmanr(no_or["buffer_%"], no_or["total_cost_mean"]).statistic,
        "spearman_WAPE_cost_shared": spearmanr(rq3_shared["WAPE"], rq3_shared["total_cost_mean"]).statistic,
        "pearson_WAPE_cost_shared": pearsonr(rq3_shared["WAPE"], rq3_shared["total_cost_mean"]).statistic}
display(rq3.round(2)); display(rq3_2x2.round(2)); corr
"""

CELL_FIG_BARS = r"""
import matplotlib.pyplot as plt
PCOL = {"P1": "#9e9e9e", "P2": "#5b8bd0", "P3": "#e0a030", "P4": "#2e9a5a", "Pstar": "#7b4fa0"}
m = res_main.groupby(["scenario", "policy"])[["total_cost", "service_level_%"]].agg(["mean", "std"])
fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
scen = list(CFG["scenarios"]); x = np.arange(len(scen)); w = 0.16
for j, pol in enumerate(POL_FIG):
    for ax, met in zip(axes, ["total_cost", "service_level_%"]):
        mu = [m.loc[(s_, pol), (met, "mean")] for s_ in scen]
        sd = [m.loc[(s_, pol), (met, "std")] for s_ in scen]
        ax.bar(x + (j - 2) * w, mu, w, yerr=sd, capsize=2, color=PCOL[pol], label=pol)
for ax, t_ in zip(axes, ["Total operating cost (simulated mVND, mean ± std, 5 seeds)", "Service level %"]):
    ax.set_xticks(x, [f"{s_}\n{CFG['scenarios'][s_]['name']}" for s_ in scen], fontsize=8); ax.set_title(t_)
lo = max(0, m[("service_level_%", "mean")].min() - 3)
axes[1].set_ylim(lo, 100.5); axes[0].legend(ncol=5, fontsize=8)
fig.tight_layout(); fig.savefig(P.figures / "m4_policy_comparison.png", dpi=130); plt.show()
"""

CELL_FIG_DAILY = r"""
lg = pd.concat(logs_main, ignore_index=True)
fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
for pol, g in lg[lg["policy"].isin(POL_FIG)].groupby("policy"):
    d = g.groupby("date").agg(cash=("cash_end", "sum"), unmet=("unmet", "sum"))
    axes[0].plot(d.index, d["cash"], color=PCOL[pol], label=pol, lw=1.3)
    axes[1].plot(d.index, d["unmet"].cumsum(), color=PCOL[pol], label=pol, lw=1.3)
axes[0].set(title="S1, seed 42: network cash at end of day (simulated mVND)", ylabel="mVND")
axes[1].set(title="Cumulative unmet demand", ylabel="mVND"); axes[0].legend(ncol=5)
fig.tight_layout(); fig.savefig(P.figures / "m4_daily_cash_S1.png", dpi=130); plt.show()
"""

CELL_FIG_HEAT = r"""
import seaborn as sns
fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
sns.heatmap(sens_cost, annot=True, fmt=".0f", cmap="Greens", ax=axes[0])
axes[0].set(title="P4 total cost", xlabel="fixed cost f per visit", ylabel="p / h")
sns.heatmap(sens_sl, annot=True, fmt=".1f", cmap="Blues", ax=axes[1])
axes[1].set(title="P4 service level %", xlabel="f", ylabel="p / h")
sns.heatmap(sens_saving, annot=True, fmt=".1f", cmap="RdYlGn", center=0, ax=axes[2])
axes[2].set(title="Saving of P4 vs P2 (%)", xlabel="f", ylabel="p / h")
fig.tight_layout(); fig.savefig(P.figures / "m4_sensitivity_heatmaps.png", dpi=130); plt.show()
"""

CELL_FIG_TRADE = r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for pol, g in trade.reset_index().groupby("policy"):
    axes[0].plot(g["avg_idle_cash_network"], g["service_level_%"], "o-", color=PCOL[pol], label=pol)
    for _, r_ in g.iterrows():
        axes[0].annotate(f"q={r_['q']}", (r_["avg_idle_cash_network"], r_["service_level_%"]), fontsize=7)
axes[0].set(title="Service level vs idle cash (S1)", xlabel="avg network idle cash (mVND)", ylabel="service level %")
axes[0].legend()
axes[1].errorbar(rq3["WAPE"], rq3["total_cost_mean"], yerr=rq3["total_cost_std"], fmt="o", color="#2e9a5a")
for name, r_ in rq3.iterrows():
    axes[1].annotate(name, (r_["WAPE"], r_["total_cost_mean"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
axes[1].set(title="RQ3: forecast WAPE vs total cost (policy P4, S1)", xlabel="holdout WAPE % (network 20)",
            ylabel="total cost")
fig.tight_layout(); fig.savefig(P.figures / "m4_tradeoff_rq3.png", dpi=130); plt.show()
"""

CELL_SAVE_A = r"""
res_main.to_parquet(P.out / "simulation_results_main.parquet", index=False)
lg.to_parquet(P.out / "simulation_logs_S1_seed42.parquet", index=False)
pd.concat(OPS.values()).to_csv(P.out / "operations_simulated.csv", index=False)
alloc.to_csv(P.out / "allocation_day1_simulated.csv", index=False)
T = P.tables
for name, tab in {"m4_main_mean_std": main_tab, "m4_savings": sav_tab, "m4_solver": solver_tab,
                  "m4_main_means": mean_tab.unstack("policy"), "m4_rop_tuning_best": rop_best_tab,
                  "m4_q_tuning": q_tune}.items():
    tab.to_csv(T / f"{name}.csv")
rop_tune.to_csv(T / "m4_rop_tuning.csv", index=False)
alloc.to_csv(T / "m4_allocation_day1.csv", index=False)
sweep.to_csv(T / "m4_budget_sweep.csv", index=False)
res_main.to_csv(T / "m4_main_all_runs.csv", index=False)
"""

CELL_SAVE_B = r"""
res_b = pd.concat([res_sens, res_trade, res_rq3], ignore_index=True)
res_b.to_parquet(P.out / "simulation_results_analysis.parquet", index=False)
T = P.tables
for name, tab in {"m4_sensitivity_saving_vs_P2": sens_saving, "m4_sensitivity_P4_service": sens_sl,
                  "m4_sensitivity_P4_cost": sens_cost, "m4_tradeoff": trade, "m4_rq3": rq3,
                  "m4_rq3_shared": rq3_shared, "m4_rq3_2x2": rq3_2x2,
                  "m4_sensitivity_saving_vs_P2default": sens_saving_default}.items():
    tab.to_csv(T / f"{name}.csv")
pd.Series(corr).to_csv(T / "m4_rq3_correlation.csv")
sens_rop.to_csv(T / "m4_sensitivity_rop_params.csv", index=False)
"""
