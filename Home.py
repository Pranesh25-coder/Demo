"""
Home.py  –  Landing page / overview dashboard
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from utils import load_data, fmt_inr, metric_card, PRIMARY, SECONDARY, SUCCESS, WARNING, DANGER

st.set_page_config(
    page_title="Loan Amount Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
  [data-testid="stSidebar"] { background: #1E293B; }
  [data-testid="stSidebar"] * { color: #CBD5E1 !important; }
  [data-testid="stSidebar"] .stSelectbox label,
  [data-testid="stSidebar"] .stSlider label { color: #94A3B8 !important; }
  .block-container { padding-top: 1.5rem; }
  h1 { color: #1E293B; }
  h2, h3 { color: #334155; }
  .stTabs [data-baseweb="tab"] { font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏦 Loan Predictor")
    st.markdown("---")
    st.markdown("""
    **Navigation**
    
    Use the pages below to explore the full ML pipeline:
    
    📊 **Home** — Dataset overview  
    🔍 **EDA** — Exploratory analysis  
    🤖 **Train Model** — Build & evaluate  
    🎯 **Predict** — Make predictions  
    """)
    st.markdown("---")
    st.caption("Dataset: Loan Approval (4,269 records)")

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("# 🏦 Loan Amount Prediction Pipeline")
st.markdown("A full end-to-end ML application — explore, train, evaluate, and predict.")
st.markdown("---")

# ── Load data ────────────────────────────────────────────────────────────────
df = load_data()

# ── KPI row ──────────────────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    metric_card("Total Records", f"{len(df):,}", colour=PRIMARY)
with col2:
    metric_card("Avg Loan Amount", fmt_inr(df["loan_amount"].mean()), colour=SECONDARY)
with col3:
    metric_card("Avg Annual Income", fmt_inr(df["income_annum"].mean()), colour=SUCCESS)
with col4:
    metric_card("Avg CIBIL Score", f"{df['cibil_score'].mean():.0f}", colour=WARNING)
with col5:
    metric_card("Features Available", "19", colour=DANGER)

st.markdown("---")

# ── Two-column charts ─────────────────────────────────────────────────────────
left, right = st.columns(2)

with left:
    st.subheader("📦 Loan Amount Distribution")
    fig = px.histogram(
        df, x="loan_amount", nbins=40,
        color_discrete_sequence=[PRIMARY],
        labels={"loan_amount": "Loan Amount (₹)"},
        template="plotly_white",
    )
    fig.update_layout(
        bargap=0.05,
        xaxis_tickformat=",.0f",
        margin=dict(t=10, b=10),
        height=300,
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("💳 CIBIL Score vs Loan Amount")
    fig2 = px.scatter(
        df.sample(min(800, len(df)), random_state=42),
        x="cibil_score", y="loan_amount",
        color="loan_status_approved",
        color_discrete_map={1: SUCCESS, 0: DANGER},
        labels={
            "cibil_score": "CIBIL Score",
            "loan_amount": "Loan Amount (₹)",
            "loan_status_approved": "Approved",
        },
        opacity=0.6,
        template="plotly_white",
    )
    fig2.update_layout(margin=dict(t=10, b=10), height=300)
    st.plotly_chart(fig2, use_container_width=True)

# ── Second row ────────────────────────────────────────────────────────────────
left2, right2 = st.columns(2)

with left2:
    st.subheader("💰 Income vs Loan Amount")
    fig3 = px.scatter(
        df.sample(min(800, len(df)), random_state=7),
        x="income_annum", y="loan_amount",
        color="education_encoded",
        color_discrete_map={1: PRIMARY, 0: SECONDARY},
        labels={
            "income_annum": "Annual Income (₹)",
            "loan_amount": "Loan Amount (₹)",
            "education_encoded": "Graduate",
        },
        opacity=0.5,
        template="plotly_white",
        trendline="ols",
    )
    fig3.update_layout(margin=dict(t=10, b=10), height=300)
    st.plotly_chart(fig3, use_container_width=True)

with right2:
    st.subheader("🏷️ Loan Amount by Approval Status")
    fig4 = px.box(
        df, x="loan_status_approved", y="loan_amount",
        color="loan_status_approved",
        color_discrete_map={1: SUCCESS, 0: DANGER},
        labels={
            "loan_status_approved": "Approved (1) / Rejected (0)",
            "loan_amount": "Loan Amount (₹)",
        },
        template="plotly_white",
    )
    fig4.update_layout(margin=dict(t=10, b=10), height=300, showlegend=False)
    st.plotly_chart(fig4, use_container_width=True)

# ── Dataset preview ───────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("🗂️ Dataset Preview")
n = st.slider("Rows to display", 5, 50, 10)
st.dataframe(df.head(n), use_container_width=True)

st.markdown("---")
st.caption("👈 Use the sidebar to navigate to EDA, Model Training, or Predictions.")
