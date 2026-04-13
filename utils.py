"""
Shared utility functions and constants for the Loan Predictor App.
"""

import pandas as pd
import numpy as np
import streamlit as st

# ── Colour palette ──────────────────────────────────────────────────────────
PRIMARY   = "#4F46E5"   # indigo
SECONDARY = "#06B6D4"   # cyan
SUCCESS   = "#10B981"   # emerald
WARNING   = "#F59E0B"   # amber
DANGER    = "#EF4444"   # red
BG_CARD   = "#F8FAFC"

# ── Feature metadata ────────────────────────────────────────────────────────
FEATURE_DISPLAY_NAMES = {
    "no_of_dependents":          "Number of Dependents",
    "income_annum":              "Annual Income (₹)",
    "loan_term":                 "Loan Term (years)",
    "cibil_score":               "CIBIL Score",
    "residential_assets_value":  "Residential Assets (₹)",
    "commercial_assets_value":   "Commercial Assets (₹)",
    "luxury_assets_value":       "Luxury Assets (₹)",
    "bank_asset_value":          "Bank Assets (₹)",
    "education_encoded":         "Education (Graduate=1)",
    "self_employed_encoded":     "Self Employed (Yes=1)",
    "loan_status_approved":      "Loan Status (Approved=1)",
    "total_assets":              "Total Assets (₹)",
    "loan_to_income_ratio":      "Loan-to-Income Ratio",
    "asset_to_loan_ratio":       "Asset-to-Loan Ratio",
    "debt_to_income_ratio":      "Debt-to-Income Ratio",
    "liquid_asset_ratio":        "Liquid Asset Ratio",
    "cibil_band":                "CIBIL Band (0-4)",
    "income_per_dependent":      "Income per Dependent (₹)",
    "non_liquid_assets":         "Non-Liquid Assets (₹)",
}

TARGET_COL = "loan_amount"

ENGINEERED_FEATURES = [
    "total_assets", "loan_to_income_ratio", "asset_to_loan_ratio",
    "debt_to_income_ratio", "liquid_asset_ratio", "cibil_band",
    "income_per_dependent", "non_liquid_assets",
]

CATEGORICAL_FEATURES = ["education_encoded", "self_employed_encoded", "loan_status_approved"]

RAW_FEATURES = [
    "no_of_dependents", "income_annum", "loan_term", "cibil_score",
    "residential_assets_value", "commercial_assets_value",
    "luxury_assets_value", "bank_asset_value",
]


def fmt_inr(value: float) -> str:
    """Format a number as Indian Rupees with lakh/crore suffixes."""
    if value >= 1e7:
        return f"₹{value/1e7:.2f} Cr"
    elif value >= 1e5:
        return f"₹{value/1e5:.2f} L"
    else:
        return f"₹{value:,.0f}"


@st.cache_data
def load_data(path: str = "data/loan_amount_modeling_dataset.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def metric_card(label: str, value: str, delta: str = "", colour: str = PRIMARY):
    st.markdown(
        f"""
        <div style="background:{BG_CARD};border-left:4px solid {colour};
                    border-radius:8px;padding:14px 18px;margin-bottom:8px;">
          <div style="font-size:12px;color:#64748B;font-weight:600;letter-spacing:.05em">
            {label.upper()}
          </div>
          <div style="font-size:24px;font-weight:700;color:#1E293B">{value}</div>
          {"<div style='font-size:12px;color:#64748B'>"+delta+"</div>" if delta else ""}
        </div>
        """,
        unsafe_allow_html=True,
    )
