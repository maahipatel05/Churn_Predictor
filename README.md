
# NeoGen — Customer Churn Prediction (Intern Project)
**Project type:** Data Science / Analytics (intern-level)  
**Duration (suggested):** 6–12 weeks (internship)  
**Goal:** Predict customer churn for a SaaS/telco client and provide a dashboard and alerting workflow to reduce churn risk.

---

## What's included
This repo contains:
- `data_prep.py` — ETL and preprocessing pipeline (ColumnTransformer based).
- `train_model.py` — Training script for logistic regression and Random Forest; saves model & transformer.
- `evaluate_model.py` — Evaluation metrics, ROC curve and reports.
- `app/app.py` — A Plotly Dash app that visualizes KPIs and exposes a quick churn prediction form.
- `simulate_data.py` — Small synthetic dataset generator (if you don't download the full dataset).
- `requirements.txt` — Python packages required.
- `project_report.md` — A 10–15 minute project report (readable and printable).
- `presentation_script.md` & `slides_outline.md` — Slide-by-slide notes and script for a 10–15 minute presentation.
- `Dockerfile` — Example Dockerfile to containerize the app (optional).
- `neo_gen_churn_project.zip` — This project archive (if you downloaded this folder as ZIP).

---

## **Important: dataset (you must download)**
Recommended public dataset for development and demo:
- **Kaggle — Telco Customer Churn** (commonly used public dataset). You can download (CSV) after logging into Kaggle:
  - Telco Customer Churn — `WA_Fn-UseC_-Telco-Customer-Churn.csv`. Citation: Kaggle dataset "Telco Customer Churn". citeturn0search0

Alternative sources and IBM samples (documented patterns and sample data):
- IBM sample/code patterns for Telco churn. citeturn0search4turn0search2

Place the CSV file as:
```
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

If you cannot access Kaggle, run `simulate_data.py` to create a small synthetic `data/raw/sample_telco_churn.csv` for testing/demo.

---

## Quick setup (Linux / macOS)
1. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate
```
2. Install dependencies:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```
3. Prepare data:
- Download the Kaggle Telco CSV and place as `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- Or run:
```bash
python simulate_data.py
```
4. Preprocess data:
```bash
python data_prep.py --input data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv --out data/processed
```
5. Train models:
```bash
python train_model.py --input data/processed/train.npz --out models/
```
6. Evaluate:
```bash
python evaluate_model.py --models models/ --input data/processed/test.npz --out reports/
```
7. Run dashboard (dev mode):
```bash
python app/app.py
# opens at http://127.0.0.1:8050
```

---

## File descriptions & where to find things
- `data_prep.py` — reads raw CSV, cleans TotalCharges, creates `tenure_bucket`, builds `ColumnTransformer` for categorical and numerical columns, saves train/test splits to `data/processed/`.
- `train_model.py` — loads processed data, trains LogisticRegression and RandomForest with simple hyperparameter choices, picks best model by AUC, saves `models/best_model.joblib` and `models/transformer.joblib`.
- `evaluate_model.py` — produces metrics and saves plots under `reports/`.
- `app/app.py` — Dash app that loads saved model & transformer, draws KPI charts from processed data, and exposes a single-customer form to score churn risk.
- `simulate_data.py` — generates ~1000-row synthetic dataset with realistic columns.
- `project_report.md` — full project narrative and results (suitable as written report).
- `presentation_script.md` — what to say during each slide for a 12-minute presentation, with slide timings.

---

## Notes & ethics
- Use public, non-sensitive datasets only.
- Always be transparent in interviews: this project is a **demonstration** built using a public telco dataset and designed to be an intern-level deliverable. If asked about company specifics, say your project was a client-facing churn module built for a SaaS/telco client while interning at NeoGen — the deliverables and scope are typical and reproducible.
- Make sure to describe which parts you actually implemented in real life vs. demonstrated.

---

If you'd like, I can:
- Walk you through running it step-by-step while you run commands locally.
- Generate a short slide deck (pptx) from `slides_outline.md` and `presentation_script.md`.
- Walk through expected interview Q&A and rehearsal script.

