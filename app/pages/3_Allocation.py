import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from common import POLICY_LABEL, SIM_NOTE, cfg, holdout_forecasts, ops, residual_blocks_xgb, sim_logs
from src.optimization.allocation import check_solution, solve_allocation
from src.simulation.demand_paths import planning_inputs

st.set_page_config(page_title="Allocation", page_icon="💰", layout="wide")
st.title("💰 Phân bổ ngân sách một kỳ (PuLP + CBC, chạy tại chỗ)")
st.caption(SIM_NOTE)

c = cfg()
C = c["costs_simulated"]
logs = sim_logs()
fc = holdout_forecasts()
o = ops(42).set_index("atm_id")
base_B = c["optimization"]["budget_ratio"] * o["mean_demand_mvnd_simulated"].sum()

with st.sidebar:
    dates = sorted(logs["date"].unique())
    day = st.select_slider("Trạng thái tồn quỹ cuối ngày", options=dates, value=dates[10],
                           format_func=lambda d: pd.Timestamp(d).strftime("%Y-%m-%d"))
    pol = st.selectbox("Lấy tồn quỹ từ mô phỏng của", list(POLICY_LABEL), index=3, format_func=POLICY_LABEL.get)
    B = st.number_input("Ngân sách B (triệu VND mô phỏng)", 0.0, 3 * base_B, float(round(base_B)), step=100.0)
    mode = st.radio("Định nghĩa ngân sách", ["new_cash", "network_cash"],
                    format_func={"new_cash": "Tiền nạp thêm ≤ B", "network_cash": "Tổng tồn sau nạp ≤ B"}.get)
    q = st.select_slider("Phân vị dịch vụ", [0.5, 0.6, 0.7, 0.8, 0.9, 0.95], value=0.9)
    cover = st.slider("Số ngày nhu cầu cần phủ", 1, 7, c["optimization"]["allocation_cover_days"])
    p = st.number_input("p (chi phí thiếu / triệu)", 0.0, 1.0, float(C["shortage_per_mvnd"]), format="%.4f")
    f = st.number_input("f (chi phí mỗi lượt)", 0.0, 50.0, float(C["fixed_per_visit"]))

st.markdown(f"Nhu cầu đưa vào = **P{int(q * 100)} của nhu cầu tích lũy {cover} ngày** (kịch bản residual block "
            "của XGBoost), không phải tổng P90 từng ngày.")
d = logs[(logs["policy"] == pol) & (logs["date"] == day)].set_index("atm_id")
atms = list(d.index)
pt = (fc[(fc["model"] == "xgboost") & (fc["origin_date"] == day)]
      .pivot(index="atm_id", columns="horizon", values="mean").reindex(atms).to_numpy())
pl = planning_inputs(pt[None], residual_blocks_xgb(), q, c["optimization"]["n_demand_scenarios"], c["seed"])
D = pl["D_eff"][0][:, :cover].sum(1)
I = np.minimum(d["cash_end"].to_numpy(), o.loc[atms, "capacity_mvnd_simulated"].to_numpy())

sol, info = solve_allocation(atms, I, o.loc[atms, "capacity_mvnd_simulated"], D, p,
                             C["holding_per_mvnd_day"], f, B, mode)
viol = check_solution(sol, B, mode)
k = st.columns(5)
k[0].metric("Trạng thái solver", info["status"])
k[1].metric("ATM được nạp", info["n_replenish"])
k[2].metric("Tiền nạp", f"{info['budget_used']:,.0f}")
k[3].metric("Thiếu hụt dự kiến", f"{sol['unmet_expected'].sum():,.0f}")
k[4].metric("Giá trị biên ngân sách", f"{info['budget_marginal_value']:.4f}",
            help="Thay đổi chi phí tối ưu khi tăng B thêm max(100, 1% B) mVND (sai phân hữu hạn của MILP)")
if viol:
    st.error(f"Vi phạm ràng buộc: {viol}")
else:
    st.success("Nghiệm thỏa mọi ràng buộc (cân bằng, sức chứa, liên kết x ≤ M·y, ngân sách).")

show = sol.sort_values("priority")[["priority", "atm_id", "cash_before", "capacity", "demand_used", "load_amount",
                                     "replenish", "unmet_expected", "cash_end_expected", "days_of_cover"]]
st.dataframe(show.round(1), use_container_width=True, height=520)
fig = px.bar(sol.sort_values("priority"), x="atm_id", y=["cash_before", "load_amount"],
             title="Tồn hiện tại + lượng nạp đề xuất", barmode="stack")
fig.add_scatter(x=sol.sort_values("priority")["atm_id"], y=sol.sort_values("priority")["demand_used"],
                mode="markers", marker=dict(symbol="line-ew-open", size=22, color="black"), name="nhu cầu cần phủ")
st.plotly_chart(fig, use_container_width=True)
