"""
pages/4_Model_Insights.py  –  Model interpretability & dataset diagnostics
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.inspection import permutation_importance, partial_dependence
from sklearn.model_selection import learning_curve
import joblib
import os
from utils import load_data, fmt_inr, FEATURE_DISPLAY_NAMES, TARGET_COL, PRIMARY, SECONDARY, SUCCESS, WARNING, DANGER

st.set_page_config(page_title="Model Insights | Loan Predictor", page_icon="💡", layout="wide")

st.markdown("""
<style>
  [data-testid="stSidebar"] { background: #1E293B; }
  [data-testid="stSidebar"] * { color: #CBD5E1 !important; }
  .block-container { padding-top: 1.5rem; }
</style>
""", unsafe_allow_html=True)

st.title("💡 Model Insights & Diagnostics")
st.markdown("Understand what drives the model's predictions and verify model health.")
st.markdown("---")

MODEL_PATH = "models/best_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.warning("⚠️ No trained model found. Please go to **🤖 Train Model** first.")
    st.stop()

@st.cache_resource
def load_bundle(path):
    return joblib.load(path)

bundle     = load_bundle(MODEL_PATH)
model      = bundle["model"]
scaler     = bundle["scaler"]
features   = bundle["features"]
model_name = bundle["name"]

df = load_data()
X = df[features].copy()
y = df[TARGET_COL].copy()

X_s = scaler.transform(X) if scaler else X.values

st.info(f"🤖 Active model: **{model_name}** | Features: **{len(features)}**")

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🌟 Feature Importance",
    "📈 Learning Curve",
    "🔬 Partial Dependence",
    "📉 Residual Analysis",
])

# ──────────────────────────────────────────────────────────────────────────────
# TAB 1  –  Feature Importance
# ──────────────────────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Feature Importance Comparison")

    if hasattr(model, "feature_importances_"):
        native_imp = pd.Series(model.feature_importances_, index=features)
        native_imp = native_imp.sort_values(ascending=True)

        fig = go.Figure(go.Bar(
            x=native_imp.values,
            y=[FEATURE_DISPLAY_NAMES.get(f, f) for f in native_imp.index],
            orientation="h",
            marker=dict(
                color=native_imp.values,
                colorscale="Blues",
                showscale=True,
                colorbar=dict(title="Importance"),
            ),
        ))
        fig.update_layout(
            template="plotly_white", height=500,
            margin=dict(t=20, b=10),
            xaxis_title="Feature Importance",
            title=f"Native Feature Importance — {model_name}",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Permutation Importance (model-agnostic)")
    n_rep = st.slider("Permutation repetitions", 5, 30, 10)
    run_perm = st.button("▶️ Compute Permutation Importance", type="primary")

    if run_perm:
        with st.spinner("Computing permutation importance…"):
            perm_result = permutation_importance(
                model, X_s, y.values,
                n_repeats=n_rep, random_state=42, scoring="r2",
            )
        perm_df = pd.DataFrame({
            "Feature": [FEATURE_DISPLAY_NAMES.get(f, f) for f in features],
            "Mean Decrease R²": perm_result.importances_mean,
            "Std": perm_result.importances_std,
        }).sort_values("Mean Decrease R²", ascending=True)

        fig_perm = px.bar(
            perm_df, x="Mean Decrease R²", y="Feature",
            error_x="Std", orientation="h",
            color="Mean Decrease R²",
            color_continuous_scale="Teal",
            template="plotly_white",
        )
        fig_perm.update_layout(height=500, margin=dict(t=20, b=10), showlegend=False)
        st.plotly_chart(fig_perm, use_container_width=True)
        st.session_state["perm_df"] = perm_df

    if "perm_df" in st.session_state and not run_perm:
        st.dataframe(st.session_state["perm_df"], use_container_width=True)

# ──────────────────────────────────────────────────────────────────────────────
# TAB 2  –  Learning Curve
# ──────────────────────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Learning Curve")
    st.markdown("Shows how model performance changes as training data grows — helps diagnose bias/variance.")
    run_lc = st.button("▶️ Compute Learning Curve", type="primary")

    if run_lc:
        with st.spinner("Computing learning curve (this may take ~30s)…"):
            train_sizes, train_scores, val_scores = learning_curve(
                model, X_s, y.values,
                train_sizes=np.linspace(0.1, 1.0, 8),
                cv=5, scoring="r2", n_jobs=-1,
            )
        lc_df = pd.DataFrame({
            "Train Size": np.tile(train_sizes, 2),
            "R² Score": np.concatenate([train_scores.mean(axis=1), val_scores.mean(axis=1)]),
            "Std": np.concatenate([train_scores.std(axis=1), val_scores.std(axis=1)]),
            "Set": ["Train"] * len(train_sizes) + ["Validation"] * len(train_sizes),
        })
        st.session_state["lc_df"] = lc_df

    if "lc_df" in st.session_state:
        lc_df = st.session_state["lc_df"]
        fig_lc = px.line(
            lc_df, x="Train Size", y="R² Score", color="Set",
            error_y="Std",
            color_discrete_map={"Train": PRIMARY, "Validation": SUCCESS},
            markers=True,
            template="plotly_white",
            title="Learning Curve",
        )
        fig_lc.update_layout(height=400, margin=dict(t=40, b=10))
        st.plotly_chart(fig_lc, use_container_width=True)

        # Interpretation
        train_final = lc_df[lc_df["Set"] == "Train"]["R² Score"].iloc[-1]
        val_final   = lc_df[lc_df["Set"] == "Validation"]["R² Score"].iloc[-1]
        gap = train_final - val_final
        if gap > 0.15:
            st.warning(f"⚠️ Train R²={train_final:.3f} vs Val R²={val_final:.3f} — gap of {gap:.3f} suggests **overfitting**.")
        elif val_final < 0.5:
            st.warning(f"⚠️ Low validation R²={val_final:.3f} — may indicate **underfitting** or weak features.")
        else:
            st.success(f"✅ Train R²={train_final:.3f}, Val R²={val_final:.3f} — model generalises well.")

# ──────────────────────────────────────────────────────────────────────────────
# TAB 3  –  Partial Dependence
# ──────────────────────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Partial Dependence Plot")
    st.markdown("Shows the marginal effect of a single feature on the predicted loan amount, holding others constant.")

    pd_feat = st.selectbox(
        "Choose feature for PDP",
        features,
        format_func=lambda c: FEATURE_DISPLAY_NAMES.get(c, c),
    )
    run_pdp = st.button("▶️ Generate PDP", type="primary")

    if run_pdp:
        feat_idx = list(features).index(pd_feat)
        with st.spinner("Computing partial dependence…"):
            pdp_result = partial_dependence(
                model, X_s, [feat_idx],
                kind="average", grid_resolution=50,
            )
        x_vals_raw = pdp_result["grid_values"][0]

        # Map scaled x back to original if scaler used
        if scaler is not None:
            x_min = X[pd_feat].min()
            x_max = X[pd_feat].max()
            x_vals = np.linspace(x_min, x_max, len(x_vals_raw))
        else:
            x_vals = x_vals_raw

        y_vals = pdp_result["average"][0]

        fig_pdp = go.Figure()
        fig_pdp.add_trace(go.Scatter(
            x=x_vals, y=y_vals,
            mode="lines+markers",
            line=dict(color=PRIMARY, width=2.5),
            name="Partial Dependence",
        ))
        fig_pdp.update_layout(
            template="plotly_white",
            xaxis_title=FEATURE_DISPLAY_NAMES.get(pd_feat, pd_feat),
            yaxis_title="Predicted Loan Amount (₹)",
            height=400,
            margin=dict(t=20, b=10),
        )
        st.plotly_chart(fig_pdp, use_container_width=True)
        st.session_state["pdp_feat"] = pd_feat

# ──────────────────────────────────────────────────────────────────────────────
# TAB 4  –  Residual Analysis
# ──────────────────────────────────────────────────────────────────────────────
with tab4:
    st.subheader("Residual Deep-Dive")

    preds_all = model.predict(X_s)
    residuals = y.values - preds_all
    rel_errors = np.abs(residuals) / y.values * 100

    res_df = df.copy()
    res_df["predicted"] = preds_all
    res_df["residual"]  = residuals
    res_df["abs_pct_error"] = rel_errors

    c1, c2 = st.columns(2)
    with c1:
        # Residuals vs Predicted
        fig_rvp = px.scatter(
            res_df.sample(min(800, len(res_df)), random_state=5),
            x="predicted", y="residual",
            opacity=0.4,
            color_discrete_sequence=[SECONDARY],
            labels={"predicted": "Predicted (₹)", "residual": "Residual"},
            template="plotly_white",
            title="Residuals vs Predicted",
        )
        fig_rvp.add_hline(y=0, line_dash="dash", line_color=DANGER)
        fig_rvp.update_layout(height=350, margin=dict(t=40, b=10))
        st.plotly_chart(fig_rvp, use_container_width=True)

    with c2:
        # Absolute % error histogram
        fig_pct = px.histogram(
            x=rel_errors, nbins=40,
            color_discrete_sequence=[WARNING],
            labels={"x": "Absolute % Error"},
            template="plotly_white",
            title="Absolute % Error Distribution",
        )
        fig_pct.update_layout(height=350, margin=dict(t=40, b=10))
        st.plotly_chart(fig_pct, use_container_width=True)

    # Error by feature
    st.subheader("Average % Error by Feature Segment")
    seg_feat = st.selectbox(
        "Segment by",
        ["cibil_band", "education_encoded", "self_employed_encoded", "loan_status_approved", "loan_term"],
        format_func=lambda c: FEATURE_DISPLAY_NAMES.get(c, c),
    )
    seg_df = res_df.groupby(seg_feat)["abs_pct_error"].mean().reset_index()
    seg_df.columns = [FEATURE_DISPLAY_NAMES.get(seg_feat, seg_feat), "Avg Abs % Error"]
    fig_seg = px.bar(
        seg_df,
        x=FEATURE_DISPLAY_NAMES.get(seg_feat, seg_feat),
        y="Avg Abs % Error",
        color="Avg Abs % Error",
        color_continuous_scale="Reds",
        template="plotly_white",
        title=f"Average % Error by {FEATURE_DISPLAY_NAMES.get(seg_feat, seg_feat)}",
    )
    fig_seg.update_layout(height=350, margin=dict(t=40, b=10), showlegend=False)
    st.plotly_chart(fig_seg, use_container_width=True)

    # Worst predictions
    st.subheader("🔎 Worst 20 Predictions")
    worst = res_df.nlargest(20, "abs_pct_error")[
        [TARGET_COL, "predicted", "residual", "abs_pct_error", "cibil_score", "income_annum", "loan_term"]
    ].rename(columns={
        TARGET_COL: "Actual",
        "predicted": "Predicted",
        "residual": "Residual",
        "abs_pct_error": "Abs % Error",
        "cibil_score": "CIBIL",
        "income_annum": "Income",
        "loan_term": "Term",
    })
    st.dataframe(worst.style.format({
        "Actual": "₹{:,.0f}",
        "Predicted": "₹{:,.0f}",
        "Residual": "₹{:,.0f}",
        "Abs % Error": "{:.1f}%",
        "Income": "₹{:,.0f}",
    }), use_container_width=True)
