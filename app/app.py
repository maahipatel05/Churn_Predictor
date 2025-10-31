# app/app.py
import dash
from dash import html, dcc, Input, Output, State
import dash_bootstrap_components as dbc
import joblib
import os
import pandas as pd
import base64

# ---------------------------- Setup ----------------------------
MODEL_DIR = 'models'
TRANS_PATH = os.path.join('data', 'processed', 'transformer.joblib')
COLS_PATH = os.path.join('data', 'processed', 'columns.joblib')
REPORTS_DIR = 'reports'

# Load transformer and columns
transformer = joblib.load(TRANS_PATH)
cols_info = joblib.load(COLS_PATH)
num_cols = cols_info.get('num_cols', [])
cat_cols = cols_info.get('cat_cols', [])

# Load available models
models = [f for f in os.listdir(MODEL_DIR) if f.endswith('.joblib')]
model_options = [{'label': m.replace('.joblib','').title(), 'value': m} for m in models]

# -------------- Helper to embed saved PNGs ----------------
def get_image_base64(path):
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        encoded = base64.b64encode(f.read()).decode()
    return f"data:image/png;base64,{encoded}"

# Example visuals from reports folder
plots = {
    "ROC Curve": get_image_base64(os.path.join(REPORTS_DIR, 'roc_comparison.png')),
    "Precision-Recall": get_image_base64(os.path.join(REPORTS_DIR, 'pr_comparison.png')),
    "Feature Importance": get_image_base64(os.path.join(REPORTS_DIR, 'permutation_feature_importance.png')),
    "Learning Curve": get_image_base64(os.path.join(REPORTS_DIR, 'learning_curve_(top_model).png')) if os.path.exists(os.path.join(REPORTS_DIR, 'learning_curve_(top_model).png')) else None,
    "Calibration Curve": get_image_base64(os.path.join(REPORTS_DIR, 'calibration_curve.png'))
}

# --------------------------- App UI ---------------------------
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.CYBORG])  # dark modern theme
server = app.server

app.title = "NeoGen InfoTech | Customer Churn Analytics Dashboard"

navbar = dbc.Navbar(
    dbc.Container([
        html.A(
            dbc.Row([
                dbc.Col(html.Img(src="https://cdn-icons-png.flaticon.com/512/2870/2870876.png", height="40px")),
                dbc.Col(dbc.NavbarBrand("NeoGen InfoTech Churn Prediction Dashboard", className="ms-2"))
            ], align="center", className="g-0"),
            href="#"
        ),
    ]),
    color="dark",
    dark=True,
    sticky="top"
)

# Input card
input_card = dbc.Card([
    dbc.CardHeader("Customer Input Panel"),
    dbc.CardBody([
        dbc.Row([
            dbc.Col(dbc.InputGroup([
                dbc.InputGroupText("Tenure (months)"),
                dbc.Input(id="tenure", type="number", value=12)
            ]), md=6),
            dbc.Col(dbc.InputGroup([
                dbc.InputGroupText("Monthly Charges ($)"),
                dbc.Input(id="monthly", type="number", value=70)
            ]), md=6),
        ], className="mb-3"),
        dbc.Row([
            dbc.Col(dbc.InputGroup([
                dbc.InputGroupText("Total Charges ($)"),
                dbc.Input(id="total", type="number", value=800)
            ]), md=6),
            dbc.Col(dbc.InputGroup([
                dbc.InputGroupText("Contract Type"),
                dbc.Select(id="contract", options=[
                    {"label": "Month-to-month", "value": "Month-to-month"},
                    {"label": "One year", "value": "One year"},
                    {"label": "Two year", "value": "Two year"}
                ], value="Month-to-month")
            ]), md=6),
        ]),
        dbc.Row([
            dbc.Col(dbc.InputGroup([
                dbc.InputGroupText("Select Model"),
                dbc.Select(id="model-select", options=model_options, value="best_model.joblib")
            ]), md=8),
            dbc.Col(dbc.Button("Predict", id="predict-btn", color="success", className="w-100"), md=4)
        ]),
        html.Div(id="prediction-output", className="mt-4 fs-5 fw-bold text-warning text-center"),
    ])
], className="shadow-lg")

# Tabs for analytics
tabs = dbc.Tabs([
    dbc.Tab(label="ROC & PR Curves", tab_id="tab-roc"),
    dbc.Tab(label="Feature Importance", tab_id="tab-importance"),
    dbc.Tab(label="Calibration & Learning", tab_id="tab-calibration"),
    dbc.Tab(label="About Project", tab_id="tab-about"),
], id="tabs", active_tab="tab-roc", className="mt-4")

content = html.Div(id="tab-content", className="p-4 bg-dark rounded shadow")

app.layout = html.Div([
    navbar,
    dbc.Container([
        html.Br(),
        dbc.Row([
            dbc.Col(input_card, md=6),
            dbc.Col(content, md=6)
        ]),
        html.Br(),
        tabs
    ], fluid=True)
])

# -------------------- Callbacks ------------------------
@app.callback(
    Output("prediction-output", "children"),
    Input("predict-btn", "n_clicks"),
    State("tenure", "value"),
    State("monthly", "value"),
    State("total", "value"),
    State("contract", "value"),
    State("model-select", "value")
)
def predict(n_clicks, tenure, monthly, total, contract, model_file):
    if not n_clicks:
        return ""
    model_path = os.path.join(MODEL_DIR, model_file)
    model = joblib.load(model_path)
    # Build one-row DataFrame for prediction
    row = {}
    for c in num_cols:
        if c == "tenure": row[c] = tenure
        elif c == "MonthlyCharges": row[c] = monthly
        elif c == "TotalCharges": row[c] = total
        else: row[c] = 0
    for c in cat_cols:
        if c == "Contract": row[c] = contract
        else: row[c] = "Unknown"
    df_row = pd.DataFrame([row])
    X_row = transformer.transform(df_row)
    prob = model.predict_proba(X_row)[0, 1]
    color = "danger" if prob > 0.6 else "warning" if prob > 0.3 else "success"
    msg = f"Predicted churn probability: {prob*100:.2f}%"
    return html.Span(msg, className=f"text-{color}")

@app.callback(
    Output("tab-content", "children"),
    Input("tabs", "active_tab")
)
def update_tab(tab):
    if tab == "tab-roc":
        imgs = []
        for title in ["ROC Curve", "Precision-Recall"]:
            if plots.get(title):
                imgs.append(html.Img(src=plots[title], className="img-fluid rounded mb-3 shadow"))
        return html.Div(imgs)
    elif tab == "tab-importance":
        return html.Img(src=plots["Feature Importance"], className="img-fluid rounded shadow")
    elif tab == "tab-calibration":
        imgs = []
        for title in ["Learning Curve", "Calibration Curve"]:
            if plots.get(title):
                imgs.append(html.Img(src=plots[title], className="img-fluid rounded mb-3 shadow"))
        return html.Div(imgs)
    elif tab == "tab-about":
        return html.Div([
            html.H4("About this Project", className="text-info"),
            html.P("""
            This dashboard showcases a full churn prediction pipeline built during the NeoGen InfoTech internship project.
            It integrates data preprocessing, model training (Logistic Regression, Random Forest, Gradient Boosting),
            evaluation metrics (ROC, PR, AUC, calibration), and visual explainability through interactive plots.
            """, className="text-light")
        ])

# ---------------------- Run ----------------------------
if __name__ == "__main__":
    app.run(debug=True, port=8050)