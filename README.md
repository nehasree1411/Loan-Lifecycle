# Loan Approval + Default Risk Prediction with Explainable AI

## Project level: **Advanced (near-capstone)**

Compared to typical beginner/intermediate DS submissions (single dataset,
single model, basic accuracy metric), this project combines:
- **Two separate prediction tasks** (approval decision + post-approval
  default risk) — a realistic two-stage lending pipeline
- **SQL** for exploration on both datasets
- **Classical ML (Logistic Regression, Random Forest, XGBoost) AND deep
  learning (Keras neural network)**, compared head-to-head
- **Explainable AI (SHAP + LIME)** — global and per-applicant explanations,
  including plain-language "reason codes"

This is genuinely advanced for a college submission. It's not a full
production capstone (no deployment/API layer, no live data pipeline), but it
covers the full real-world lifecycle: data → SQL → cleaning → ML → DL →
explainability.

## Setup

```
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost tensorflow shap lime
```

Dataset:
This project uses a **single unified dataset**, `data/loan_lifecycle_dataset.csv`,
covering the full loan lifecycle: application → approval decision → (for
approved loans only) default outcome. It's synthetic but built with
realistic relationships (e.g. higher credit history → higher approval rate;
higher LTV/lower credit score → higher default rate among approved loans),
so the whole pipeline runs immediately.

**Important design point:** `Status` (default) is only populated for rows
where `Loan_Status == 'Y'` (approved). A loan that was never approved was
never disbursed, so it has no default outcome — notebook 03 filters to
approved rows before doing anything with `Status`. This mirrors a real data
leakage trap in credit modeling: you can't predict default on money that was
never lent out.

If you want to swap in real data later, keep the same column names as this
file — it merges the schemas of the [Loan Prediction Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset)
(approval-stage fields) and the [Loan Default Dataset](https://www.kaggle.com/datasets/yasserh/loan-default-dataset)
(underwriting/servicing fields) into one table.

## Run order

| # | Notebook | What it does |
|---|---|---|
| 1 | `01_approval_data_prep_sql.ipynb` | Loads the unified dataset, uses ALL rows + application-intake columns, SQL exploration, cleaning, feature engineering for approval |
| 2 | `02_approval_model_training.ipynb` | Trains & evaluates the approval model |
| 3 | `03_default_data_prep_sql.ipynb` | Loads the unified dataset, filters to `Loan_Status == 'Y'` only, uses underwriting columns, SQL exploration, cleaning, feature engineering for default risk |
| 4 | `04_default_model_training_ml_dl.ipynb` | Trains XGBoost **and** a neural network for default risk, compares them |
| 5 | `05_explainable_ai.ipynb` | SHAP + LIME explanations for both models |

## Folder structure expected

```
data/
  loan_lifecycle_dataset.csv          <- single source file (provided)
  approval_cleaned_readable.csv       <- notebook 01 output
  approval_cleaned_encoded.csv        <- notebook 01 output
  approval_predictions.csv            <- notebook 02 output
  default_cleaned_readable.csv        <- notebook 03 output
  default_cleaned_encoded.csv         <- notebook 03 output
  default_predictions.csv             <- notebook 04 output
models/     <- saved model files (.pkl, .h5)
```

## What to highlight in your report/viva

- Why default risk needs a *different* dataset/target than approval (they're
  genuinely different business decisions in real lending)
- The XGBoost vs neural network trade-off (accuracy vs interpretability vs
  training cost)
- What SHAP/LIME revealed that a plain accuracy score wouldn't show
- The fairness/explainability angle — a real regulatory concern in lending
