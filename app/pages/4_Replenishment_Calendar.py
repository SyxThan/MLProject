import pandas as pd
import plotly.express as px
import streamlit as st

from common import POLICY_LABEL, SIM_NOTE, sim_logs

st.set_page_config(page_title="Replenishment Calendar", page_icon="📅", layout="wide")
st.title("📅 Lịch tiếp quỹ")
st.caption("Lượng tiền được nạp (chuyến đến nơi) theo ATM × ngày — kịch bản S1, seed 42. " + SIM_NOTE)

logs = sim_logs()
pol = st.sidebar.selectbox("Chính sách", list(POLICY_LABEL), index=3, format_func=POLICY_LABEL.get)
d = logs[logs["policy"] == pol]
pv = d.pivot(index="atm_id", columns="date", values="loaded")
pv = pv.loc[sorted(pv.index, key=lambda s: int(s[1:]))]
fig = px.imshow(pv, aspect="auto", color_continuous_scale="Greens", labels=dict(color="mVND nạp"),
                title=f"Lượng nạp — {POLICY_LABEL[pol]}")
so = d[d["unmet"] > 1e-6]
fig.add_scatter(x=so["date"], y=so["atm_id"], mode="markers", marker=dict(symbol="x", color="red", size=7),
                name="thiếu tiền")
fig.update_layout(height=620)
st.plotly_chart(fig, use_container_width=True)

c = st.columns(4)
c[0].metric("Tổng lượt", int(d["visit"].sum()))
c[1].metric("Lượt TB / ngày", f"{d.groupby('date')['visit'].sum().mean():.1f}")
c[2].metric("ATM-ngày thiếu tiền", int((d["unmet"] > 1e-6).sum()))
c[3].metric("Tiền trả về quỹ (không vừa ATM)", f"{d['returned'].sum():,.0f}")

st.subheader("So sánh số lượt theo ngày trong tuần")
w = logs.assign(dow=pd.to_datetime(logs["date"]).dt.day_name()).groupby(["policy", "dow"])["visit"].sum().reset_index()
order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
st.plotly_chart(px.bar(w, x="dow", y="visit", color="policy", barmode="group", category_orders={"dow": order}),
                use_container_width=True)
st.download_button("Tải lịch (CSV)", d[d["visit"]][["date", "atm_id", "loaded"]].to_csv(index=False),
                   file_name=f"replenishment_{pol}.csv")
