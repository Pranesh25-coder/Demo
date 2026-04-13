"""
pages/1_EDA.py  –  Exploratory Data Analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
from utils import load_data, fmt_inr, FEATURE_DISPLAY_NAMES, TARGET_COL, PRIMARY, SECONDARY, SUCCESS, WARNING

st.set_page_config(page_title="EDA | Loan Predictor", page_icon="🔍", layout="wide")

st.markdown("""
<style>
  [data-testid="stSidebar"] { background: #1E293B; }
  [data-testid="stSidebar"] * { color: #CBD5E1 !important; }
  .block-container { padding-top: 1.5rem; }
</style>
""", unsafe_allow_html=True)

st.title("🔍 Exploratory Data Analysis")
st.markdown("Dig into the distribution, correlations, and relationships in the loan dataset.")
st.markdown("---")

df = load_data()
all_features = [c for c in df.columns if c != TARGET_COL]

# ── Sidebar filters ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 EDA Filters")
    st.markdown("---")
    cibil_range = st.slider("CIBIL Score Range", 300, 900, (300, 900))
    income_range = st.slider(
        "Annual Income (₹ Lakhs)",
        int(df.income_annum.min() / 1e5),
        int(df.income_annum.max() / 1e5),
        (int(df.income_annum.min() / 1e5), int(df.income_annum.max() / 1e5)),
    )
    edu_filter = st.multiselect("Education", ["Graduate", "Not Graduate"], default=["Graduate", "Not Graduate"])
    emp_filter = st.multiselect("Employment", ["Employed", "Self-Employed"], default=["Employed", "Self-Employed"])

# Apply filters
mask = (
    df.cibil_score.between(*cibil_range) &
    df.income_annum.between(income_range[0] * 1e5, income_range[1] * 1e5)
)
edu_vals = []
if "Graduate" in edu_filter: edu_vals.append(1)
if "Not Graduate" in edu_filter: edu_vals.append(0)
if edu_vals:
    mask &= df.education_encoded.isin(edu_vals)

emp_vals = []
if "Self-Employed" in emp_filter: emp_vals.append(1)
if "Employed" in emp_filter: emp_vals.append(0)
if emp_vals:
    mask &= df.self_employed_encoded.isin(emp_vals)

dff = df[mask].copy()
st.caption(f"📌 Showing **{len(dff):,}** records after filters (of {len(df):,} total)")

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 Distributions", "📈 Correlations", "🔗 Feature Relationships", "📋 Summary Stats"])

# ──────────────────────────────────────────────────────────────────────────────
# TAB 1 – Distributions
# ──────────────────────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Feature Distributions")
    col_pick = st.selectbox(
        "Select feature",
        all_features,
        format_func=lambda c: FEATURE_DISPLAY_NAMES.get(c, c),
    )

    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(
            dff, x=col_pick, nbins=35,
            color_discrete_sequence=[PRIMARY],
            labels={col_pick: FEATURE_DISPLAY_NAMES.get(col_pick, col_pick)},
            template="plotly_white",
            marginal="box",
        )
        fig.update_layout(height=350, margin=dict(t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        # vs loan_amount scatter
        fig2 = px.scatter(
            dff.sample(min(600, len(dff)), random_state=1),
            x=col_pick, y=TARGET_COL,
            color="loan_status_approved",
            color_discrete_map={1: SUCCESS, 0: "#EF4444"},
            labels={
                col_pick: FEATURE_DISPLAY_NAMES.get(col_pick, col_pick),
                TARGET_COL: "Loan Amount (₹)",
                "loan_status_approved": "Approved",
            },
            opacity=0.55,
            template="plotly_white",
            trendline="ols",
        )
        fig2.update_layout(height=350, margin=dict(t=20, b=10))
        st.plotly_chart(fig2, use_container_width=True)

    # Pair comparison by approval
    st.subheader("Loan Amount by Approval Status & Education")
    c3, c4 = st.columns(2)
    with c3:
        fig3 = px.violin(
            dff, y=TARGET_COL, x="loan_status_approved",
            color="loan_status_approved",
            color_discrete_map={1: SUCCESS, 0: "#EF4444"},
            box=True, points="outliers",
            labels={"loan_status_approved": "Approved", TARGET_COL: "Loan Amount (₹)"},
            template="plotly_white",
        )
        fig3.update_layout(height=320, showlegend=False, margin=dict(t=20, b=10))
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        fig4 = px.box(
            dff, x="education_encoded", y=TARGET_COL,
            color="self_employed_encoded",
            color_discrete_map={1: WARNING, 0: SECONDARY},
            labels={
                "education_encoded": "Graduate (1=Yes)",
                TARGET_COL: "Loan Amount (₹)",
                "self_employed_encoded": "Self Employed",
            },
            template="plotly_white",
        )
        fig4.update_layout(height=320, margin=dict(t=20, b=10))
        st.plotly_chart(fig4, use_container_width=True)

# ──────────────────────────────────────────────────────────────────────────────
# TAB 2 – Correlations
# ──────────────────────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Correlation Heatmap")
    numeric_cols = dff.select_dtypes(include=np.number).columns.tolist()
    corr = dff[numeric_cols].corr()

    fig_heat = px.imshow(
        corr,
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        text_auto=".2f",
        aspect="auto",
        template="plotly_white",
    )
    fig_heat.update_layout(height=600, margin=dict(t=20, b=10))
    fig_heat.update_traces(textfont_size=9)
    st.plotly_chart(fig_heat, use_container_width=True)

    # Top correlations with target
    st.subheader(f"Top Correlations with `{TARGET_COL}`")
    target_corr = corr[TARGET_COL].drop(TARGET_COL).sort_values(key=abs, ascending=False).head(15)
    colors = [SUCCESS if v > 0 else "#EF4444" for v in target_corr.values]
    fig_bar = go.Figure(go.Bar(
        x=target_corr.values,
        y=[FEATURE_DISPLAY_NAMES.get(f, f) for f in target_corr.index],
        orientation="h",
        marker_color=colors,
    ))
    fig_bar.update_layout(
        xaxis_title="Pearson Correlation",
        template="plotly_white",
        height=420,
        margin=dict(t=10, b=10),
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# ──────────────────────────────────────────────────────────────────────────────
# TAB 3 – Feature Relationships
# ──────────────────────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Interactive Scatter: Any Two Features")
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        x_feat = st.selectbox("X-axis", all_features, index=all_features.index("income_annum"),
                               format_func=lambda c: FEATURE_DISPLAY_NAMES.get(c, c))
    with fc2:
        remaining = [f for f in all_features if f != x_feat]
        y_feat = st.selectbox("Y-axis", [TARGET_COL] + remaining,
                               format_func=lambda c: FEATURE_DISPLAY_NAMES.get(c, c))
    with fc3:
        color_feat = st.selectbox("Color by", ["loan_status_approved", "education_encoded", "self_employed_encoded", "cibil_band"],
                                   format_func=lambda c: FEATURE_DISPLAY_NAMES.get(c, c))

    sample = dff.sample(min(800, len(dff)), random_state=99)
    fig_sc = px.scatter(
        sample, x=x_feat, y=y_feat, color=color_feat,
        labels={
            x_feat: FEATURE_DISPLAY_NAMES.get(x_feat, x_feat),
            y_feat: FEATURE_DISPLAY_NAMES.get(y_feat, y_feat),
            color_feat: FEATURE_DISPLAY_NAMES.get(color_feat, color_feat),
        },
        opacity=0.6,
        template="plotly_white",
        trendline="ols",
        height=450,
    )
    fig_sc.update_layout(margin=dict(t=20, b=10))
    st.plotly_chart(fig_sc, use_container_width=True)

    # CIBIL band breakdown
    st.subheader("Loan Amount by CIBIL Band")
    band_labels = {0: "Poor (300-400)", 1: "Fair (400-550)", 2: "Good (550-700)", 3: "Very Good (700-750)", 4: "Excellent (750-900)"}
    dff2 = dff.copy()
    dff2["CIBIL Band"] = dff2["cibil_band"].map(band_labels)
    fig_band = px.box(
        dff2, x="CIBIL Band", y=TARGET_COL,
        color="CIBIL Band",
        category_orders={"CIBIL Band": list(band_labels.values())},
        labels={TARGET_COL: "Loan Amount (₹)"},
        template="plotly_white",
    )
    fig_band.update_layout(height=380, showlegend=False, margin=dict(t=20, b=10))
    st.plotly_chart(fig_band, use_container_width=True)

# ──────────────────────────────────────────────────────────────────────────────
# TAB 4 – Summary Stats
# ──────────────────────────────────────────────────────────────────────────────
with tab4:
    st.subheader("Descriptive Statistics")
    desc = dff.describe().T
    desc.index = [FEATURE_DISPLAY_NAMES.get(i, i) for i in desc.index]
    st.dataframe(desc.style.format("{:.2f}"), use_container_width=True)

    st.subheader("Missing Values & Data Types")
    info_df = pd.DataFrame({
        "Feature": [FEATURE_DISPLAY_NAMES.get(c, c) for c in df.columns],
        "Type": df.dtypes.values,
        "Missing": df.isnull().sum().values,
        "Unique Values": df.nunique().values,
    })
    st.dataframe(info_df, use_container_width=True)
