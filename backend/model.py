# backend/model.py
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import os
import numpy as np

MODEL_PATH = 'startup_model.pkl'

def train_model(df):
    df = df.copy()
    df['profit_label'] = (df['profit_loss'] == 'profit').astype(int)
    X = df[['employees', 'investment_crore', 'year']]
    y = df['profit_label']
    # ✅ FIX: Add class_weight='balanced' to handle the imbalanced dataset.
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)
    return model

def load_or_train_model(data_path='data/startups.csv'):
    df = pd.read_csv(data_path)
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
    else:
        model = train_model(df)
    return model, df