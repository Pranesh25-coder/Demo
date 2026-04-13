# 🏦 Loan Amount Prediction — Streamlit ML App

A full end-to-end machine learning pipeline built with Streamlit for predicting loan amounts.

## 📁 Project Structure

```
loan_predictor_app/
├── Home.py                          # Landing page & KPI dashboard
├── pages/
│   ├── 1_EDA.py                     # Exploratory Data Analysis
│   ├── 2_Train_Model.py             # Model training & benchmarking
│   ├── 3_Predict.py                 # Single & batch prediction
│   └── 4_Model_Insights.py         # Feature importance, PDP, residuals
├── data/
│   └── loan_amount_modeling_dataset.csv
├── models/                          # Auto-created when you train
├── utils.py                         # Shared helpers & constants
├── requirements.txt
└── .streamlit/config.toml           # UI theme config
```

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
streamlit run Home.py
```

The app will open at `http://localhost:8501`

## 🗺️ App Pages

| Page | Description |
|------|-------------|
| 🏠 **Home** | Dataset overview, KPIs, key charts |
| 🔍 **EDA** | Filterable distributions, correlations, scatter explorer |
| 🤖 **Train Model** | Train 7 models, compare metrics, feature importance |
| 🎯 **Predict** | Single applicant form + batch CSV upload |
| 💡 **Model Insights** | Permutation importance, learning curve, PDP, residuals |

## ⚙️ ML Pipeline

**Models available:**
- Ridge / Lasso / ElasticNet
- Random Forest / Extra Trees
- Gradient Boosting
- XGBoost

**Features engineered from raw data:**
- `total_assets`, `loan_to_income_ratio`, `asset_to_loan_ratio`
- `debt_to_income_ratio`, `liquid_asset_ratio`, `cibil_band`
- `income_per_dependent`, `non_liquid_assets`

## 📦 Dataset
- 4,269 loan applicant records
- Target: `loan_amount`
- 19 features (8 raw + 8 engineered + 3 encoded)
"# Demo" 
