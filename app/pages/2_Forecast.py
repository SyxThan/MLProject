import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import demand_history, holdout_forecasts, table

st.set_page_config(page_title="Forecast", page_icon="📈", layout="wide")
st.title("📈 Dự báo nhu cầu 7 ngày")
st.caption("Dự báo cho giai đoạn simulation_holdout, lập hằng ngày bởi model đã fit trên dữ liệu đến 1998-03-09 "
           "(notebook 03; lịch NN5 đã dời +1 ngày). Dải phân vị: conformal residual (P50–P80–P90). Dự án không xuất P10 nên dải chỉ có nửa trên.")

fc = holdout_forecasts()
hist = demand_history()
atms = sorted(fc["atm_id"].unique(), key=lambda s: int(s[1:]))
origins = sorted(fc["origin_date"].unique())
c1, c2, c3 = st.columns(3)
atm = c1.selectbox("ATM", atms)
origin = c2.select_slider("Ngày gốc (dữ liệu đến hết ngày này)", options=origins, value=origins[14],
                          format_func=lambda d: pd.Timestamp(d).strftime("%Y-%m-%d"))
models = c3.multiselect("Model điểm", ["xgboost", "random_forest", "knn", "svr", "decision_tree", "linear_ols", "ridge",
                         "dow_mean_8w", "seasonal_naive"],
                        default=["xgboost", "seasonal_naive"])

o = pd.Timestamp(origin)
h = hist[(hist["atm_id"] == atm) & hist["date"].between(o - pd.Timedelta(days=21), o + pd.Timedelta(days=7))]
f = fc[(fc["atm_id"] == atm) & (fc["origin_date"] == origin)]
q = f[f["model"] == "xgb_conformal"].sort_values("target_date")

fig = go.Figure()
fig.add_trace(go.Scatter(x=q["target_date"], y=q["p90"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
fig.add_trace(go.Scatter(x=q["target_date"], y=q["p50"], fill="tonexty", fillcolor="rgba(46,154,90,0.18)",
                         line=dict(color="#2e9a5a", width=2), name="P50 (conformal)"))
fig.add_trace(go.Scatter(x=q["target_date"], y=q["p80"], line=dict(color="#2e9a5a", dash="dot"), name="P80"))
fig.add_trace(go.Scatter(x=q["target_date"], y=q["p90"], line=dict(color="#2e9a5a", dash="dash"), name="P90"))
for m, col in zip(models, ["#1f4e8c", "#9e9e9e", "#e0a030", "#7b4fa0", "#c0392b", "#16a085", "#8e5a2b", "#d35400", "#34495e"]):
    g = f[f["model"] == m].sort_values("target_date")
    fig.add_trace(go.Scatter(x=g["target_date"], y=g["mean"], mode="lines+markers", line=dict(color=col), name=m))
past, fut = h[h["date"] <= o], h[h["date"] > o]
fig.add_trace(go.Scatter(x=past["date"], y=past["demand_mvnd"], mode="lines+markers", line=dict(color="black"),
                         name="thực tế (quá khứ)"))
fig.add_trace(go.Scatter(x=fut["date"], y=fut["demand_mvnd"], mode="markers", marker=dict(color="black", symbol="x", size=9),
                         name="thực tế (sau ngày gốc)"))
fig.add_vline(x=o, line_dash="dot")
fig.update_layout(height=520, yaxis_title="triệu VND mô phỏng", title=f"{atm} — dự báo từ ngày gốc {o.date()}",
                  legend=dict(orientation="h", yanchor="top", y=-0.15))
st.plotly_chart(fig, use_container_width=True)

st.subheader("Độ chính xác backtest (M3)")
t = table("m3_backtest_overall.csv")
st.dataframe(t.pivot(index="model", columns="view", values="WAPE").round(2).sort_values("all_111"),
             use_container_width=True)
st.caption("WAPE % trên tập kiểm tra, 12 ngày gốc theo tuần (1997-12-15 → 1998-03-02). SARIMA/ETS chỉ chạy cho mạng lưới 20 ATM.")
