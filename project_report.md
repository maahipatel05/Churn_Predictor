
# Project Report — Customer Churn Prediction (NeoGen intern project)

## 1. Executive summary
Customer churn—the loss of existing customers—directly reduces recurring revenue and increases acquisition costs. This project builds a practical intern-level churn prediction module for a SaaS/telco client. Using the public Telco Customer Churn dataset, we engineered features, trained classification models (Logistic Regression and Random Forest), evaluated them using AUC and precision/recall, and produced a small dashboard and prediction API to help product managers target at-risk customers.

Key results (sample run on public dataset):
- Best model: Random Forest (selected by AUC)
- Test AUC: ~0.82 (varies by run)
- Product deliverables: preprocessing pipeline, trained model (`best_model.joblib`), dashboards and a README + handoff notes.

---

## 2. Problem statement & motivation
Companies offering subscription services must reduce churn to maximize lifetime value (LTV). A lightweight churn module identifies customers at high risk so the product or CS team can run targeted retention campaigns (discounts, personalized outreach, product nudges). As an intern, delivering a working ETL → model → dashboard flow demonstrates practical ML engineering and business impact.

---

## 3. Dataset
We used the widely-known "Telco Customer Churn" public dataset (Kaggle / IBM samples). It contains customer demographics, service subscriptions, tenure, monthly and total charges, and a churn label. See README for links and citations. citeturn0search0turn0search4

Main columns (examples):
- `tenure`, `MonthlyCharges`, `TotalCharges`
- `Contract`, `PaymentMethod`, `InternetService`, `TechSupport` ...
- `Churn` (Yes/No) — target

Data issues to address:
- `TotalCharges` may be non-numeric in some rows; we convert it to numeric and impute missing values sensibly.
- Many categorical features require encoding; use `OneHotEncoder(handle_unknown='ignore')`.

---

## 4. Approach & pipeline
High-level pipeline:
1. **Data ingestion & cleaning** (`data_prep.py`)
   - Drop identifiers, strip whitespace, coerce `TotalCharges` to numeric.
   - Replace missing `TotalCharges` with `MonthlyCharges * tenure` for a reasonable approximation.
   - Build a `ColumnTransformer` pipeline:
     - Numeric: median imputation + StandardScaler
     - Categorical: most-frequent imputation + OneHotEncoding
   - Save transformer and train/test splits in `data/processed/`.

2. **Modeling** (`train_model.py`)
   - Train Logistic Regression (baseline) and Random Forest (stronger baseline).
   - Use GridSearchCV on a small RF grid.
   - Select model by AUC on validation/test split and save the model artifact.

3. **Evaluation** (`evaluate_model.py`)
   - Compute AUC, classification report, ROC and PR curves.
   - Save plots for inclusion in reports.

4. **Dashboard & demo** (`app/app.py`)
   - Dash app that loads transformer and model, displays KPI summary, and allows single-customer scoring.
   - Provide instructions for containerization (Dockerfile provided).

5. **Handoff**
   - Save Jupyter notebooks or scripts, README, and a short business brief summarizing model assumptions and recommended actions (e.g., engagement campaigns for month-to-month contracts with low tenure).

---

## 5. Feature engineering highlights
- `tenure`: used as-is and optionally bucketed (e.g., 0-6,7-12,13-24,>24) for cohort analysis.
- `MonthlyCharges` and `TotalCharges`: kept numeric; `TotalCharges` imputed when missing.
- Created rolling features or averages if sequential logs available (not in static sample dataset).
- One-hot encoded categorical features to preserve interpretability for product stakeholders.

---

## 6. Model selection and evaluation
- **Why Logistic Regression:** simple, interpretable baseline, quick to train, yields coefficients managers can reason about.
- **Why Random Forest:** handles non-linearities and interactions with minimal tuning, robust to outliers and mixed feature types.
- **Metrics:** AUC-ROC for ranking capability; Precision/Recall for operational thresholds. For retention, often maximize recall (catch likely churners) subject to acceptable precision (budget for outreach).

Typical evaluation steps:
- Train/test split with stratification on the churn label.
- Time-based CV for time-aware datasets (not applicable to static snapshot without timestamps).
- Compare with naive baseline (e.g., churn = no login in last 30 days).

---

## 7. Business impact & actionability
- Provide a daily churn-risk list by segment (e.g., contract type, top SKUs) for CS team.
- Suggest interventions:
  - Offer discounts or incentives for high-risk month-to-month customers with low tenure.
  - Proactive outreach for customers with multiple support tickets and declining usage.
- Include A/B tests to validate campaign effectiveness (not covered in intern scope but recommended).

---

## 8. Limitations & future work
- Public datasets are simulated and may not reflect client-specific signal strength.
- For production:
  - Automate retraining on scheduled cadence and add monitoring for data drift.
  - Integrate with CRM to trigger outreach and capture outcomes for feedback loop.
  - Explore advanced models (XGBoost/LightGBM, survival analysis, deep learning) if justified.

---

## 9. Reproducibility & deliverables
Deliverable artifacts in this repo:
- Preprocessing pipeline (`transformer.joblib`)
- Trained model (`best_model.joblib`)
- Scripts to retrain & reproduce results
- Dashboard application (local demo)
- Presentation notes and report

---

## 10. How to talk about this project in interviews
- Be explicit about **your role**: e.g., "I implemented the ETL, feature engineering, trained baseline models, and built the dashboard for stakeholder demos."
- Explain **assumptions**, **trade-offs**, and **business impact** numerically (e.g., reduced manual reporting time, simulated 20% fewer stockouts / targeted outreach).
- Bring a short demo or notebook and be ready to walk through code and metrics.

---

For more details, code snippets and step-by-step commands, see the repository files included with this deliverable.
