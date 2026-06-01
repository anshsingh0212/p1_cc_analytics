"""
app.py -- Consumer Credit-Card Transaction Analytics & Anomaly Dashboard
Reads the aggregate CSVs produced by sql/03_extracts.sql and the model
artifacts from train_model.py. Run:  streamlit run dashboard/app.py
"""
import json, os
import pandas as pd
import streamlit as st
import plotly.express as px

OUT = os.path.join(os.path.dirname(__file__), "..", "outputs")
load = lambda f: pd.read_csv(os.path.join(OUT, f))

st.set_page_config(page_title="Card Transaction Analytics", layout="wide")
st.title("💳 Consumer Credit-Card Transaction Analytics & Anomaly Dashboard")
st.caption("1M+ transactions · PostgreSQL + Python · spend trends, merchant-category KPIs and fraud risk")

kpi = load("kpis.csv").iloc[0]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total spend", f"${kpi.total_spend/1e6:.1f}M")
c2.metric("Transactions", f"{int(kpi.total_txns):,}")
c3.metric("Active cards", f"{int(kpi.active_cards):,}")
c4.metric("Avg ticket", f"${kpi.avg_ticket:,.2f}")
c5.metric("Fraud rate", f"{kpi.fraud_rate_pct:.2f}%", f"${kpi.fraud_dollars/1e6:.2f}M lost")

st.divider()
left, right = st.columns(2)

with left:
    st.subheader("Monthly spend & fraud rate")
    m = load("monthly_trend.csv")
    fig = px.bar(m, x="ym", y="spend", labels={"ym": "", "spend": "Spend ($)"})
    fig.add_scatter(x=m["ym"], y=m["fraud_rate_pct"], yaxis="y2",
                    name="Fraud rate %", mode="lines+markers")
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="Fraud %"),
                      showlegend=False, height=320, margin=dict(t=10))
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Fraud rate by hour of day")
    h = load("hourly_fraud.csv")
    fig = px.line(h, x="hr", y="fraud_rate_pct", markers=True,
                  labels={"hr": "Hour", "fraud_rate_pct": "Fraud %"})
    fig.update_layout(height=320, margin=dict(t=10))
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Merchant-category KPIs")
cat = load("category_kpis.csv")
fig = px.scatter(cat, x="spend", y="fraud_rate_pct", size="txns", color="category",
                 hover_name="category", labels={"spend": "Spend ($)", "fraud_rate_pct": "Fraud %"})
fig.update_layout(height=380, margin=dict(t=10))
st.plotly_chart(fig, use_container_width=True)

a, b = st.columns(2)
with a:
    st.subheader("Customer segments (spend quartiles)")
    st.dataframe(load("segments.csv"), use_container_width=True, hide_index=True)
with b:
    st.subheader("Spend & fraud by state")
    st.dataframe(load("state_kpis.csv"), use_container_width=True, hide_index=True)

st.divider()
st.subheader("🤖 Model performance & highest-risk transactions")
try:
    m = json.load(open(os.path.join(OUT, "model_metrics.json")))
    best = m["results"][m["best_model"]]
    x1, x2, x3, x4 = st.columns(4)
    x1.metric("Model", m["best_model"].upper())
    x2.metric("PR-AUC", best["pr_auc"])
    x3.metric("Precision @ top-2%", best["precision@2pct"])
    x4.metric("Recall @ top-2%", best["recall@2pct"])
except FileNotFoundError:
    st.info("Run src/train_model.py to populate model metrics.")

try:
    st.dataframe(load("scored_top500.csv").head(50), use_container_width=True, hide_index=True)
except FileNotFoundError:
    pass
