# simulate_data.py
import pandas as pd
import numpy as np
import os

os.makedirs('data/raw', exist_ok=True)
np.random.seed(42)

n = 3000
customerID = [f"CUST{100000+i}" for i in range(n)]
gender = np.random.choice(['Male','Female'], n)
tenure = np.random.randint(0, 72, n)
monthly_charges = np.round(np.random.uniform(10, 200, n), 2)
total_charges = np.round(np.where(tenure==0, monthly_charges,
                                  monthly_charges*tenure + np.random.uniform(-20,20,n)), 2)
contract = np.random.choice(['Month-to-month','One year','Two year'], n, p=[0.55,0.25,0.20])
payment = np.random.choice(['Electronic check','Mailed check','Bank transfer','Credit card'], n)
support_tickets = np.random.poisson(0.5, n)
avg_session_minutes = np.round(np.random.exponential(30, n),1)
logins_30d = np.random.poisson(5, n)
featureA_usage = np.random.poisson(3, n)
featureB_usage = np.random.poisson(2, n)
senior = np.random.choice([0,1], n, p=[0.88,0.12])
partner = np.random.choice(['Yes','No'], n, p=[0.45,0.55])

p_churn = (0.45 - tenure/200) + (monthly_charges-20)/400 + (support_tickets*0.05) + np.where(contract=='Month-to-month',0.08, -0.05)
p_churn = np.clip(p_churn, 0.02, 0.85)
churn = np.array([np.random.choice([1,0], p=[p,1-p]) for p in p_churn])

df = pd.DataFrame({
    'customerID': customerID,
    'gender': gender,
    'SeniorCitizen': senior,
    'Partner': partner,
    'tenure': tenure,
    'MonthlyCharges': monthly_charges,
    'TotalCharges': total_charges,
    'Contract': contract,
    'PaymentMethod': payment,
    'SupportTickets': support_tickets,
    'AvgSessionMinutes': avg_session_minutes,
    'Logins30d': logins_30d,
    'FeatureAUsage': featureA_usage,
    'FeatureBUsage': featureB_usage,
    'Churn': churn
})

out_path = 'data/raw/sample_saas_customer_data.csv'
df.to_csv(out_path, index=False)
print(f"Saved synthetic dataset to {out_path} ({len(df)} rows)")