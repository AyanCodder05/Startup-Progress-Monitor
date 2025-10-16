# backend/model.py
import os
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier

# Path to save the trained model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "startup_model.pkl")

def train_model(df):
    """
    Train a RandomForest model using the startup dataset.
    Adds a binary target column 'profit_label' based on 'profit_loss' column.
    """
    df = df.copy()
    df['profit_label'] = (df['profit_loss'] == 'profit').astype(int)
    
    # Features and target
    X = df[['employees', 'investment_crore', 'year']]
    y = df['profit_label']
    
    # Train model with class weights to handle imbalance
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight='balanced'
    )
    model.fit(X, y)
    
    # Save model for later use
    joblib.dump(model, MODEL_PATH)
    return model


def load_or_train_model(data_path=None):
    """
    Load the trained model if it exists, otherwise train a new one using startups.csv.
    """
    # Build the dataset path dynamically (works on Streamlit Cloud too)
    if data_path is None:
        data_path = os.path.join(os.path.dirname(__file__), "data", "startups.csv")

    # Load dataset
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    df = pd.read_csv(data_path)

    # Load model if already trained
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
    else:
        model = train_model(df)

    return model, df
