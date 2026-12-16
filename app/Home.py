"""Overview KPI page.  Run:  streamlit run app/Home.py"""
import pandas as pd
import streamlit as st

from common import FIG, POLICY_LABEL, SIM_NOTE, cfg, sim_results, table

st.set_page_config(page_title="ATM Cash Management", page_icon="🏧", layout="wide")
st.title("🏧 Dự báo nhu cầu tiền mặt & tối ưu tiếp quỹ ATM")
st.caption("Dự báo tốt hơn → Phân bổ hợp lý hơn → Tiếp quỹ đúng lúc hơn → Giảm chi phí, tăng Service Level")
st.info(SIM_NOTE)

c = cfg()
res = sim_results()
main = res[res["exp"] == "main"]
s1 = main[main["scenario"] == "S1"].groupby("policy")[["total_cost", "service_level_%", "avg_idle_cash_network", "visits"]].mean()
fc = table("m3_backtest_overall.csv")
best = fc[(fc["view"] == "all_111")].sort_values("WAPE").iloc[0]
naive = fc[(fc["view"] == "all_111") & (fc["model"] == "seasonal_naive")]["WAPE"].iloc[0]

k = st.columns(3) + st.columns(2)
k[0].metric("ATM trong mạng lưới", c["network"]["n_atm"], help="Chọn theo tứ phân vị độ biến động (CV)")
k[1].metric("WAPE dự báo tốt nhất (backtest)", f"{best['WAPE']:.1f}%", f"{best['WAPE'] - naive:.1f} điểm vs Naive",
            delta_color="inverse", help=f"Model: {best['model']}")
k[2].metric("Chi phí P4 vs P2 (S1)", f"{s1.loc['P4', 'total_cost']:.0f}",
            f"{(s1.loc['P4', 'total_cost'] / s1.loc['P2', 'total_cost'] - 1) * 100:.1f}%", delta_color="inverse")
k[3].metric("Service level P4 (S1)", f"{s1.loc['P4', 'service_level_%']:.2f}%")
k[4].metric("Tiền nhàn rỗi TB P4 vs P2", f"{s1.loc['P4', 'avg_idle_cash_network']:.0f}",
            f"{(s1.loc['P4', 'avg_idle_cash_network'] / s1.loc['P2', 'avg_idle_cash_network'] - 1) * 100:.1f}%",
            delta_color="inverse")

st.subheader("So sánh chính sách — kịch bản S1 (trung bình 5 seed)")
t = s1.rename(index=POLICY_LABEL).rename(columns={"total_cost": "Tổng chi phí", "service_level_%": "Service level %",
                                                  "avg_idle_cash_network": "Tiền nhàn rỗi TB", "visits": "Lượt tiếp quỹ"})
st.dataframe(t.style.format("{:.1f}"), use_container_width=True)

col1, col2 = st.columns(2)
for col, f, cap in [(col1, "m4_policy_comparison.png", "Chi phí & service level theo kịch bản"),
                    (col2, "m4_tradeoff_rq3.png", "Trade-off & RQ3: chất lượng dự báo → chi phí")]:
    if (FIG / f).exists():
        col.image(str(FIG / f), caption=cap, use_container_width=True)

try:
    rq = table("m4_rq3_correlation.csv", index_col=0).iloc[:, 0]
    st.success(f"**RQ3:** cùng policy P4, thứ hạng chi phí trùng thứ hạng WAPE của nguồn dự báo "
               f"(Spearman = {rq['spearman_WAPE_cost']:.2f}, Pearson = {rq['pearson_WAPE_cost']:.2f}).")
except Exception:
    pass
st.caption("Các trang bên trái: giám sát ATM · dự báo · phân bổ (chạy PuLP) · lịch tiếp quỹ · mô phỏng.")
