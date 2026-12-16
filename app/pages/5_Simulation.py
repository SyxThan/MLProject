import plotly.express as px
import streamlit as st

from common import FIG, POLICY_COLOR, POLICY_LABEL, SIM_NOTE, cfg, sim_results, table

st.set_page_config(page_title="Simulation", page_icon="🧪", layout="wide")
st.title("🧪 Kết quả mô phỏng vận hành")
st.caption("70 ngày simulation_holdout, 5 seed dữ liệu vận hành mô phỏng (42–46). " + SIM_NOTE)

c = cfg()
res = sim_results()
main = res[res["exp"] == "main"]
scen = st.sidebar.multiselect("Kịch bản", list(c["scenarios"]), default=list(c["scenarios"]),
                              format_func=lambda s: f"{s} · {c['scenarios'][s]['name']}")
pols = st.sidebar.multiselect("Chính sách", list(POLICY_LABEL), default=list(POLICY_LABEL), format_func=POLICY_LABEL.get)
metric = st.sidebar.selectbox("Chỉ số", ["total_cost", "service_level_%", "stockout_atm_days", "unmet_demand",
                                         "avg_idle_cash_network", "visits", "shortage_cost", "fixed_cost", "holding_cost"])
m = main[main["scenario"].isin(scen) & main["policy"].isin(pols)]
agg = m.groupby(["scenario", "policy"])[metric].agg(["mean", "std"]).reset_index()
fig = px.bar(agg, x="scenario", y="mean", error_y="std", color="policy", barmode="group",
             color_discrete_map=POLICY_COLOR, title=f"{metric} (mean ± std)")
st.plotly_chart(fig, use_container_width=True)
st.dataframe(m.groupby(["scenario", "policy"])[["total_cost", "service_level_%", "stockout_atm_days",
                                                 "avg_idle_cash_network", "visits"]].mean().round(2),
             use_container_width=True)

st.subheader("Tiết kiệm của P4 (so theo cặp từng seed)")
st.dataframe(table("m4_savings.csv", header=[0, 1], index_col=0).round(2), use_container_width=True)

tabs = st.tabs(["Độ nhạy p/h × f", "Trade-off phân vị", "RQ3 dự báo → quyết định"])
with tabs[0]:
    if (FIG / "m4_sensitivity_heatmaps.png").exists():
        st.image(str(FIG / "m4_sensitivity_heatmaps.png"), use_container_width=True)
    st.dataframe(table("m4_sensitivity_saving_vs_P2.csv", index_col=0), use_container_width=True)
with tabs[1]:
    st.dataframe(table("m4_tradeoff.csv"), use_container_width=True)
with tabs[2]:
    if (FIG / "m4_tradeoff_rq3.png").exists():
        st.image(str(FIG / "m4_tradeoff_rq3.png"), use_container_width=True)
    st.dataframe(table("m4_rq3.csv", index_col=0).round(2), use_container_width=True)
