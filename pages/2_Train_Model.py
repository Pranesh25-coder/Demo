"""
pages/2_Train_Model.py  –  Model Training & Evaluation
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score, mean_absolute_percentage_error)
from xgboost import XGBRegressor
import joblib
import os
from utils import load_data, fmt_inr, FEATURE_DISPLAY_NAMES, TARGET_COL, PRIMARY, SECONDARY, SUCCESS, WARNING, DANGER

st.set_page_config(page_title="Train Model | Loan Predictor", page_icon="🤖", layout="wide")

st.markdown("""
<style>
  [data-testid="stSidebar"] { background: #1E293B; }
  [data-testid="stSidebar"] * { color: #CBD5E1 !important; }
  .block-container { padding-top: 1.5rem; }
</style>
""", unsafe_allow_html=True)

st.title("🤖 Model Training & Evaluation")
st.markdown("Configure, train, and benchmark multiple ML models against each other.")
st.markdown("---")

df = load_data()
all_features = [c for c in df.columns if c != TARGET_COL]

# ── Sidebar: Training config ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🤖 Training Config")
    st.markdown("---")

    st.markdown("**Feature Selection**")
    selected_features = st.multiselect(
        "Select features to train on",
        all_features,
        default=all_features,
        format_func=lambda c: FEATURE_DISPLAY_NAMES.get(c, c),
    )

    st.markdown("---")
    st.markdown("**Data Split**")
    test_size = st.slider("Test set size (%)", 10, 40, 20) / 100
    random_seed = st.number_input("Random seed", value=42, step=1)

    st.markdown("---")
    st.markdown("**Scaling**")
    scaler_choice = st.selectbox("Feature scaler", ["None", "StandardScaler", "RobustScaler"])

    st.markdown("---")
    st.markdown("**Models to Train**")
    use_ridge    = st.checkbox("Ridge Regression", value=True)
    use_lasso    = st.checkbox("Lasso Regression", value=True)
    use_elastic  = st.checkbox("ElasticNet", value=False)
    use_rf       = st.checkbox("Random Forest", value=True)
    use_et       = st.checkbox("Extra Trees", value=False)
    use_gbm      = st.checkbox("Gradient Boosting", value=True)
    use_xgb      = st.checkbox("XGBoost", value=True)

    st.markdown("---")
    st.markdown("**Hyperparameters**")
    with st.expander("Ridge / Lasso / ElasticNet"):
        alpha_lin = st.number_input("Alpha", value=1.0, min_value=0.001, step=0.1)
    with st.expander("Random Forest / Extra Trees"):
        n_est_tree = st.slider("n_estimators", 50, 500, 200, step=50)
        max_depth_tree = st.slider("max_depth", 2, 20, 10)
    with st.expander("Gradient Boosting"):
        n_est_gbm = st.slider("n_estimators (GBM)", 50, 500, 200, step=50)
        lr_gbm = st.number_input("learning_rate (GBM)", value=0.1, min_value=0.001, step=0.01, format="%.3f")
    with st.expander("XGBoost"):
        n_est_xgb = st.slider("n_estimators (XGB)", 50, 500, 200, step=50)
        lr_xgb = st.number_input("learning_rate (XGB)", value=0.1, min_value=0.001, step=0.01, format="%.3f")
        max_depth_xgb = st.slider("max_depth (XGB)", 2, 12, 6)

    st.markdown("---")
    train_btn = st.button("🚀 Train All Selected Models", type="primary", use_container_width=True)

# ── Guard ────────────────────────────────────────────────────────────────────
if not selected_features:
    st.warning("Please select at least one feature from the sidebar.")
    st.stop()

# ── Build model registry ──────────────────────────────────────────────────────
model_registry = {}
if use_ridge:   model_registry["Ridge"]             = Ridge(alpha=alpha_lin)
if use_lasso:   model_registry["Lasso"]             = Lasso(alpha=alpha_lin, max_iter=5000)
if use_elastic: model_registry["ElasticNet"]        = ElasticNet(alpha=alpha_lin, max_iter=5000)
if use_rf:      model_registry["Random Forest"]     = RandomForestRegressor(n_estimators=n_est_tree, max_depth=max_depth_tree, random_state=random_seed, n_jobs=-1)
if use_et:      model_registry["Extra Trees"]       = ExtraTreesRegressor(n_estimators=n_est_tree, max_depth=max_depth_tree, random_state=random_seed, n_jobs=-1)
if use_gbm:     model_registry["Gradient Boosting"] = GradientBoostingRegressor(n_estimators=n_est_gbm, learning_rate=lr_gbm, random_state=random_seed)
if use_xgb:     model_registry["XGBoost"]           = XGBRegressor(n_estimators=n_est_xgb, learning_rate=lr_xgb, max_depth=max_depth_xgb, random_state=random_seed, verbosity=0)

if not model_registry:
    st.warning("Select at least one model to train.")
    st.stop()

# ── Prepare data ──────────────────────────────────────────────────────────────
X = df[selected_features].copy()
y = df[TARGET_COL].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=random_seed
)

if scaler_choice == "StandardScaler":
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
elif scaler_choice == "RobustScaler":
    scaler = RobustScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
else:
    scaler = None
    X_train_s = X_train.values
    X_test_s  = X_test.values

# ── Show split info ───────────────────────────────────────────────────────────
info_c1, info_c2, info_c3 = st.columns(3)
info_c1.info(f"🏋️ Training set: **{len(X_train):,}** rows")
info_c2.info(f"🧪 Test set: **{len(X_test):,}** rows")
info_c3.info(f"📐 Features: **{len(selected_features)}**")

# ── Train on button click ─────────────────────────────────────────────────────
if train_btn:
    results = {}
    best_model = None
    best_r2 = -np.inf
    best_name = ""

    progress_bar = st.progress(0, text="Training models…")
    status = st.empty()

    for i, (name, model) in enumerate(model_registry.items()):
        status.text(f"Training {name}…")
        model.fit(X_train_s, y_train)
        preds = model.predict(X_test_s)

        mae  = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2   = r2_score(y_test, preds)
        mape = mean_absolute_percentage_error(y_test, preds) * 100

        results[name] = {"MAE": mae, "RMSE": rmse, "R²": r2, "MAPE (%)": mape,
                         "model": model, "preds": preds}
        if r2 > best_r2:
            best_r2 = r2
            best_model = model
            best_name = name

        progress_bar.progress((i + 1) / len(model_registry),
                               text=f"Trained {i+1}/{len(model_registry)}: {name}")

    progress_bar.empty()
    status.empty()
    st.success(f"✅ Training complete! Best model: **{best_name}** (R² = {best_r2:.4f})")

    # Save best model
    os.makedirs("models", exist_ok=True)
    joblib.dump({"model": best_model, "scaler": scaler,
                 "features": selected_features, "name": best_name}, "models/best_model.pkl")
    st.session_state["train_results"] = results
    st.session_state["best_name"] = best_name
    st.session_state["y_test"] = y_test.values
    st.session_state["selected_features"] = selected_features

# ── Display results if trained ────────────────────────────────────────────────
if "train_results" in st.session_state:
    results  = st.session_state["train_results"]
    best_name = st.session_state["best_name"]
    y_test_arr = st.session_state["y_test"]

    st.markdown("---")
    st.subheader("📊 Model Comparison")

    metrics_df = pd.DataFrame(
        {name: {k: v for k, v in m.items() if k not in ("model", "preds")}
         for name, m in results.items()}
    ).T.reset_index().rename(columns={"index": "Model"})
    metrics_df = metrics_df.sort_values("R²", ascending=False)

    # Highlight best row
    def highlight_best(row):
        return ["background-color: #D1FAE5; font-weight:bold" if row["Model"] == best_name
                else "" for _ in row]

    styled = metrics_df.style.apply(highlight_best, axis=1).format({
        "MAE": "{:,.0f}", "RMSE": "{:,.0f}", "R²": "{:.4f}", "MAPE (%)": "{:.2f}"
    })
    st.dataframe(styled, use_container_width=True)

    # ── Bar charts ────────────────────────────────────────────────────────────
    tab_r2, tab_mae, tab_rmse, tab_mape = st.tabs(["R² Score", "MAE", "RMSE", "MAPE (%)"])

    def bar_chart(col, higher_better=True):
        sorted_df = metrics_df.sort_values(col, ascending=not higher_better)
        colours = [SUCCESS if n == best_name else PRIMARY for n in sorted_df["Model"]]
        fig = go.Figure(go.Bar(
            x=sorted_df["Model"], y=sorted_df[col],
            marker_color=colours,
            text=sorted_df[col].apply(lambda v: f"{v:.4f}" if col == "R²" else f"{v:,.0f}"),
            textposition="outside",
        ))
        fig.update_layout(template="plotly_white", height=320, margin=dict(t=30, b=10),
                          yaxis_title=col)
        st.plotly_chart(fig, use_container_width=True)

    with tab_r2:   bar_chart("R²", higher_better=True)
    with tab_mae:  bar_chart("MAE", higher_better=False)
    with tab_rmse: bar_chart("RMSE", higher_better=False)
    with tab_mape: bar_chart("MAPE (%)", higher_better=False)

    # ── Actual vs Predicted (best model) ─────────────────────────────────────
    st.markdown("---")
    st.subheader(f"🎯 Actual vs Predicted — {best_name}")
    preds_best = results[best_name]["preds"]
    residuals  = y_test_arr - preds_best

    c_left, c_right = st.columns(2)
    with c_left:
        avp_df = pd.DataFrame({"Actual": y_test_arr, "Predicted": preds_best})
        fig_avp = px.scatter(
            avp_df, x="Actual", y="Predicted",
            opacity=0.45, template="plotly_white",
            color_discrete_sequence=[PRIMARY],
            labels={"Actual": "Actual Loan Amount (₹)", "Predicted": "Predicted Loan Amount (₹)"},
        )
        mn, mx = avp_df.min().min(), avp_df.max().max()
        fig_avp.add_shape(type="line", x0=mn, y0=mn, x1=mx, y1=mx,
                          line=dict(color=DANGER, dash="dash", width=1.5))
        fig_avp.update_layout(height=360, margin=dict(t=20, b=10))
        st.plotly_chart(fig_avp, use_container_width=True)

    with c_right:
        fig_res = px.histogram(
            x=residuals, nbins=40,
            color_discrete_sequence=[SECONDARY],
            labels={"x": "Residual (Actual − Predicted)"},
            template="plotly_white",
        )
        fig_res.add_vline(x=0, line_color=DANGER, line_dash="dash")
        fig_res.update_layout(height=360, margin=dict(t=20, b=10), title="Residual Distribution")
        st.plotly_chart(fig_res, use_container_width=True)

    # ── Feature Importance (tree models) ─────────────────────────────────────
    best_model_obj = results[best_name]["model"]
    if hasattr(best_model_obj, "feature_importances_"):
        st.markdown("---")
        st.subheader(f"🌟 Feature Importance — {best_name}")
        imp = pd.Series(best_model_obj.feature_importances_,
                        index=selected_features).sort_values(ascending=True).tail(15)
        fig_imp = go.Figure(go.Bar(
            x=imp.values,
            y=[FEATURE_DISPLAY_NAMES.get(f, f) for f in imp.index],
            orientation="h",
            marker_color=PRIMARY,
        ))
        fig_imp.update_layout(template="plotly_white", height=420,
                              margin=dict(t=20, b=10), xaxis_title="Importance")
        st.plotly_chart(fig_imp, use_container_width=True)

    # ── Download best model ───────────────────────────────────────────────────
    st.markdown("---")
    if os.path.exists("models/best_model.pkl"):
        with open("models/best_model.pkl", "rb") as f:
            st.download_button(
                "⬇️  Download Best Model (.pkl)",
                data=f,
                file_name=f"best_model_{best_name.replace(' ', '_')}.pkl",
                mime="application/octet-stream",
            )
else:
    st.info("👈 Configure training options in the sidebar and click **Train All Selected Models**.")
