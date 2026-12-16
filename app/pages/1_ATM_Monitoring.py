import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from common import (POLICY_LABEL, SIM_NOTE, days_to_stockout, holdout_forecasts, ops, risk_level,
                    sim_logs)

st.set_page_config(page_title="ATM Monitoring", page_icon="🏧", layout="wide")
st.title("📍 Giám sát ATM")
st.caption("Nhật ký mô phỏng kịch bản S1, seed 42. " + SIM_NOTE)

logs = sim_logs()
fc = holdout_forecasts()
o = ops(42).set_index("atm_id")
pol = st.sidebar.selectbox("Chính sách", list(POLICY_LABEL), index=3, format_func=POLICY_LABEL.get)
dates = sorted(logs["date"].unique())
day = st.sidebar.select_slider("Ngày (cuối ngày)", options=dates, value=dates[20],
                               format_func=lambda d: pd.Timestamp(d).strftime("%Y-%m-%d"))

d = logs[(logs["policy"] == pol) & (logs["date"] == day)].set_index("atm_id")
pt = (fc[(fc["model"] == "xgboost") & (fc["origin_date"] == day)]
      .pivot(index="atm_id", columns="horizon", values="mean").reindex(d.index))
dts = days_to_stockout(d["cash_end"].to_numpy(), pt.to_numpy())
view = pd.DataFrame({
    "Tồn cuối ngày": d["cash_end"].round(1),
    "Sức chứa": o.loc[d.index, "capacity_mvnd_simulated"],
    "% đầy": (d["cash_end"] / o.loc[d.index, "capacity_mvnd_simulated"] * 100).round(1),
    "Nhu cầu hôm nay": d["demand"].round(1),
    "Thiếu hôm nay": d["unmet"].round(1),
    "Ngày tới khi hết tiền (dự báo)": np.round(dts, 2),
})
view["Mức rủi ro"] = [risk_level(x) for x in dts]
view = view.sort_values("Ngày tới khi hết tiền (dự báo)")

c = st.columns(4)
c[0].metric("Tổng tồn quỹ mạng lưới", f"{view['Tồn cuối ngày'].sum():,.0f}")
c[1].metric("ATM rủi ro cao (< 1 ngày)", int((dts < 1).sum()))
c[2].metric("ATM thiếu tiền hôm nay", int((d["unmet"] > 1e-6).sum()))
c[3].metric("Lượt nạp hôm nay", int(d["visit"].sum()))

st.dataframe(view, use_container_width=True, height=560)
fig = px.bar(view.reset_index(), x="atm_id", y="Ngày tới khi hết tiền (dự báo)", color="Mức rủi ro",
             color_discrete_map={"🔴 Cao": "#d64545", "🟠 Trung bình": "#e0a030", "🟢 Thấp": "#2e9a5a"},
             title="Số ngày còn đủ tiền theo dự báo XGBoost (giới hạn 7 ngày)")
st.plotly_chart(fig, use_container_width=True)

atm = st.selectbox("Diễn biến một ATM", list(d.index))
h = logs[(logs["policy"] == pol) & (logs["atm_id"] == atm)]
fig2 = px.line(h, x="date", y=["cash_end", "demand"], title=f"{atm}: tồn cuối ngày và nhu cầu ({POLICY_LABEL[pol]})")
fig2.add_hline(y=float(o.loc[atm, "capacity_mvnd_simulated"]), line_dash="dot", annotation_text="sức chứa")
st.plotly_chart(fig2, use_container_width=True)
