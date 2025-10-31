# data_prep.py
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

def load_data(path):
    return pd.read_csv(path)

def clean_and_transform(df):
    # Remove ID
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
    # Trim whitespace
    for c in df.select_dtypes(include=['object']).columns:
        df[c] = df[c].str.strip()
    # Ensure TotalCharges numeric
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        mask = df['TotalCharges'].isna()
        if mask.any():
            df.loc[mask, 'TotalCharges'] = df.loc[mask, 'MonthlyCharges'] * df.loc[mask, 'tenure']
    # Target numeric
    if 'Churn' in df.columns:
        df['Churn'] = df['Churn'].astype(int)
    return df

def build_transformer(df):
    # numeric and categorical detection
    num_cols = df.select_dtypes(include=['int64','float64']).columns.tolist()
    if 'Churn' in num_cols:
        num_cols.remove('Churn')
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()

    num_pipeline = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler())
    ])

    # OneHotEncoder compatibility across sklearn versions
    try:
        ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown='ignore', sparse=False)

    cat_pipeline = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('ohe', ohe)
    ])

    preprocessor = ColumnTransformer([
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols)
    ])

    return preprocessor, num_cols, cat_cols

def run(input_path='data/raw/sample_saas_customer_data.csv', out_dir='data/processed'):
    print("Loading raw data from:", input_path)
    df = load_data(input_path)
    print("Raw shape:", df.shape)
    df = clean_and_transform(df)
    preprocessor, num_cols, cat_cols = build_transformer(df)

    X = df.drop(columns=['Churn'])
    y = df['Churn'].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    print("Fitting transformer on training data...")
    preprocessor.fit(X_train)

    X_train_p = preprocessor.transform(X_train)
    X_test_p = preprocessor.transform(X_test)

    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, 'train.npz'), X=X_train_p, y=y_train)
    np.savez_compressed(os.path.join(out_dir, 'test.npz'), X=X_test_p, y=y_test)

    joblib.dump(preprocessor, os.path.join(out_dir, 'transformer.joblib'))
    joblib.dump({'num_cols': num_cols, 'cat_cols': cat_cols}, os.path.join(out_dir, 'columns.joblib'))

    print("Preprocessing complete. Processed files saved to:", out_dir)

if __name__ == '__main__':
    run()