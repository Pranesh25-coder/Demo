"""
pages/3_Predict.py  –  Single & Batch Prediction
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib
import os
import io
from utils import load_data, fmt_inr, FEATURE_DISPLAY_NAMES, TARGET_COL, PRIMARY, SECONDARY, SUCCESS, WARNING, DANGER, metric_card

st.set_page_config(page_title="Predict | Loan Predictor", page_icon="🎯", layout="wide")

st.markdown("""
<style>
  [data-testid="stSidebar"] { background: #1E293B; }
  [data-testid="stSidebar"] * { color: #CBD5E1 !important; }
  .block-container { padding-top: 1.5rem; }
</style>
""", unsafe_allow_html=True)

st.title("🎯 Loan Amount Prediction")
st.markdown("Use your trained model to predict loan amounts for individual applicants or bulk CSV uploads.")
st.markdown("---")

# ── Load model ────────────────────────────────────────────────────────────────
MODEL_PATH = "models/best_model.pkl"

@st.cache_resource
def load_model(path):
    return joblib.load(path)

if not os.path.exists(MODEL_PATH):
    st.warning("⚠️ No trained model found. Please go to **🤖 Train Model** and train a model first.")
    st.stop()

bundle = load_model(MODEL_PATH)
model      = bundle["model"]
scaler     = bundle["scaler"]
features   = bundle["features"]
model_name = bundle["name"]

st.success(f"✅ Loaded: **{model_name}** | Features: {len(features)}")

df_ref = load_data()


def preprocess(X: pd.DataFrame):
    """Apply scaler if one was used during training."""
    if scaler is not None:
        return scaler.transform(X[features])
    return X[features].values


def predict_single(inputs: dict) -> float:
    row = pd.DataFrame([inputs])
    # Derived features
    row["total_assets"] = (row.get("residential_assets_value", pd.Series([0])).values[0] +
                           row.get("commercial_assets_value", pd.Series([0])).values[0] +
                           row.get("luxury_assets_value", pd.Series([0])).values[0] +
                           row.get("bank_asset_value", pd.Series([0])).values[0])
    row["loan_to_income_ratio"]  = row["loan_amount_hint"] / row["income_annum"] if "loan_amount_hint" in row.columns else 3.0
    row["asset_to_loan_ratio"]   = row["total_assets"] / max(row["loan_amount_hint"].values[0] if "loan_amount_hint" in row.columns else 1e7, 1)
    row["debt_to_income_ratio"]  = row["total_assets"] / max(row["income_annum"].values[0] * row["loan_term"].values[0], 1)
    row["liquid_asset_ratio"]    = row["bank_asset_value"] / max(row["total_assets"].values[0], 1)
    cibil = row["cibil_score"].values[0]
    row["cibil_band"]            = 0 if cibil <= 400 else (1 if cibil <= 550 else (2 if cibil <= 700 else (3 if cibil <= 750 else 4)))
    row["income_per_dependent"]  = row["income_annum"] / (row["no_of_dependents"] + 1)
    row["non_liquid_assets"]     = row["total_assets"] - row["bank_asset_value"]
    # Keep only model features
    for f in features:
        if f not in row.columns:
            row[f] = 0
    X = row[features]
    if scaler is not None:
        X_scaled = scaler.transform(X)
    else:
        X_scaled = X.values
    return float(model.predict(X_scaled)[0])


# ── Tabs ─────────────────────────────────────────────────────────────────────
tab_single, tab_batch = st.tabs(["👤 Single Applicant", "📂 Batch Upload"])

# ─────────────────────────────────────────────────────────────────────────────
# Single prediction
# ─────────────────────────────────────────────────────────────────────────────
with tab_single:
    st.subheader("👤 Enter Applicant Details")

    with st.form("single_pred_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**Personal Info**")
            no_of_dependents = st.slider("Number of Dependents", 0, 5, 2)
            education = st.selectbox("Education", ["Graduate", "Not Graduate"])
            self_employed = st.selectbox("Employment Type", ["Employed", "Self-Employed"])

        with c2:
            st.markdown("**Financial Info**")
            income_annum = st.number_input("Annual Income (₹)", min_value=200000, max_value=9900000, value=5000000, step=100000)
            loan_term = st.select_slider("Loan Term (years)", options=[2,4,6,8,10,12,14,16,18,20], value=10)
            cibil_score = st.slider("CIBIL Score", 300, 900, 650)
            loan_status_approved = st.selectbox("Loan Status", ["Approved", "Rejected"])

        with c3:
            st.markdown("**Asset Values (₹)**")
            residential_assets_value = st.number_input("Residential Assets", min_value=0, max_value=30000000, value=5000000, step=100000)
            commercial_assets_value  = st.number_input("Commercial Assets",  min_value=0, max_value=20000000, value=3000000, step=100000)
            luxury_assets_value      = st.number_input("Luxury Assets",      min_value=0, max_value=40000000, value=10000000, step=100000)
            bank_asset_value         = st.number_input("Bank Assets",         min_value=0, max_value=15000000, value=4000000, step=100000)

        submitted = st.form_submit_button("🔮 Predict Loan Amount", type="primary", use_container_width=True)

    if submitted:
        total_assets = residential_assets_value + commercial_assets_value + luxury_assets_value + bank_asset_value
        edu_enc   = 1 if education == "Graduate" else 0
        emp_enc   = 1 if self_employed == "Self-Employed" else 0
        stat_enc  = 1 if loan_status_approved == "Approved" else 0
        cibil_band = 0 if cibil_score <= 400 else (1 if cibil_score <= 550 else (2 if cibil_score <= 700 else (3 if cibil_score <= 750 else 4)))
        income_per_dep = income_annum / (no_of_dependents + 1)
        non_liquid = total_assets - bank_asset_value

        # Build feature dict using only model features
        feature_map = {
            "no_of_dependents": no_of_dependents,
            "income_annum": income_annum,
            "loan_term": loan_term,
            "cibil_score": cibil_score,
            "residential_assets_value": residential_assets_value,
            "commercial_assets_value": commercial_assets_value,
            "luxury_assets_value": luxury_assets_value,
            "bank_asset_value": bank_asset_value,
            "education_encoded": edu_enc,
            "self_employed_encoded": emp_enc,
            "loan_status_approved": stat_enc,
            "total_assets": total_assets,
            "loan_to_income_ratio": 3.0,  # placeholder; model predicts loan_amount
            "asset_to_loan_ratio": total_assets / 1e7,
            "debt_to_income_ratio": total_assets / max(income_annum * loan_term, 1),
            "liquid_asset_ratio": bank_asset_value / max(total_assets, 1),
            "cibil_band": cibil_band,
            "income_per_dependent": income_per_dep,
            "non_liquid_assets": non_liquid,
        }

        row = pd.DataFrame([{f: feature_map[f] for f in features}])
        X_input = scaler.transform(row) if scaler else row.values
        prediction = float(model.predict(X_input)[0])

        st.markdown("---")
        r1, r2, r3, r4 = st.columns(4)
        with r1: metric_card("Predicted Loan Amount", fmt_inr(prediction), colour=SUCCESS)
        with r2: metric_card("Total Assets", fmt_inr(total_assets), colour=PRIMARY)
        with r3: metric_card("Annual Income", fmt_inr(income_annum), colour=SECONDARY)
        with r4: metric_card("Asset-to-Loan Ratio", f"{total_assets/max(prediction,1):.2f}x", colour=WARNING)

        # Gauge chart
        st.markdown("### Predicted Amount Gauge")
        max_loan = df_ref[TARGET_COL].max()
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prediction,
            number={"prefix": "₹", "valueformat": ",.0f"},
            delta={"reference": df_ref[TARGET_COL].mean(), "valueformat": ",.0f"},
            title={"text": "Predicted Loan Amount vs Dataset Mean"},
            gauge={
                "axis": {"range": [0, max_loan]},
                "bar": {"color": SUCCESS},
                "steps": [
                    {"range": [0, max_loan * 0.33], "color": "#FEE2E2"},
                    {"range": [max_loan * 0.33, max_loan * 0.66], "color": "#FEF3C7"},
                    {"range": [max_loan * 0.66, max_loan], "color": "#D1FAE5"},
                ],
                "threshold": {
                    "line": {"color": DANGER, "width": 3},
                    "thickness": 0.75,
                    "value": df_ref[TARGET_COL].mean(),
                },
            },
        ))
        fig_gauge.update_layout(height=300, margin=dict(t=30, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Percentile
        pct = (df_ref[TARGET_COL] <= prediction).mean() * 100
        st.info(f"📈 This predicted loan amount is higher than **{pct:.1f}%** of all loans in the dataset.")

        # Feature contribution breakdown
        if hasattr(model, "feature_importances_"):
            st.markdown("### Feature Contribution (Importance × Value)")
            imp = model.feature_importances_
            row_vals = row.values[0]
            contrib = pd.DataFrame({
                "Feature": [FEATURE_DISPLAY_NAMES.get(f, f) for f in features],
                "Importance": imp,
                "Normalised Value": (row_vals - df_ref[features].mean().values) / (df_ref[features].std().values + 1e-9),
            })
            contrib["Contribution"] = contrib["Importance"] * contrib["Normalised Value"].abs()
            contrib = contrib.sort_values("Contribution", ascending=True).tail(10)
            fig_contrib = go.Figure(go.Bar(
                x=contrib["Contribution"], y=contrib["Feature"],
                orientation="h", marker_color=PRIMARY,
            ))
            fig_contrib.update_layout(template="plotly_white", height=320, margin=dict(t=20, b=10))
            st.plotly_chart(fig_contrib, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# Batch prediction
# ─────────────────────────────────────────────────────────────────────────────
with tab_batch:
    st.subheader("📂 Batch Prediction via CSV Upload")

    # Template download
    template_cols = features
    template_df = df_ref[features].head(5).copy()
    csv_template = template_df.to_csv(index=False).encode()
    st.download_button(
        "⬇️  Download CSV Template",
        data=csv_template,
        file_name="loan_batch_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload CSV for batch prediction", type=["csv"])

    if uploaded:
        try:
            batch_df = pd.read_csv(uploaded)
            st.success(f"✅ Loaded {len(batch_df):,} rows")
            st.dataframe(batch_df.head(5), use_container_width=True)

            # Fill missing feature columns with dataset median
            for f in features:
                if f not in batch_df.columns:
                    batch_df[f] = df_ref[f].median()

            X_batch = batch_df[features]
            if scaler:
                X_batch_s = scaler.transform(X_batch)
            else:
                X_batch_s = X_batch.values

            preds_batch = model.predict(X_batch_s)
            batch_df["predicted_loan_amount"] = preds_batch

            st.markdown("---")
            st.subheader("📊 Prediction Results")

            r1, r2, r3 = st.columns(3)
            with r1: metric_card("Records Predicted", f"{len(batch_df):,}", colour=PRIMARY)
            with r2: metric_card("Avg Predicted Amount", fmt_inr(preds_batch.mean()), colour=SUCCESS)
            with r3: metric_card("Max Predicted Amount", fmt_inr(preds_batch.max()), colour=WARNING)

            st.dataframe(batch_df[["predicted_loan_amount"] + features].head(20), use_container_width=True)

            # Distribution of predictions
            fig_dist = px.histogram(
                x=preds_batch, nbins=40,
                color_discrete_sequence=[PRIMARY],
                labels={"x": "Predicted Loan Amount (₹)"},
                template="plotly_white",
                title="Distribution of Predicted Loan Amounts",
            )
            fig_dist.update_layout(height=320, margin=dict(t=40, b=10))
            st.plotly_chart(fig_dist, use_container_width=True)

            # Download results
            out_csv = batch_df.to_csv(index=False).encode()
            st.download_button(
                "⬇️  Download Predictions CSV",
                data=out_csv,
                file_name="loan_predictions.csv",
                mime="text/csv",
            )
        except Exception as e:
            st.error(f"Error processing file: {e}")
