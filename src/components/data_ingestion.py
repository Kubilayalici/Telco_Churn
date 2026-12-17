from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "notebook" / "data" / "Telco-Customer-Churn.csv"
MODEL = ROOT / "artifacts" / "churn.joblib"


def load_data(path=DATA):
    df = pd.read_csv(path)
    if df.customerID.isna().any() or not df.customerID.is_unique:
        raise ValueError("Expected one row per customer")
    if not df.Churn.isin(["Yes", "No"]).all():
        raise ValueError("Unexpected churn label")
    df["TotalCharges"] = pd.to_numeric(
        df.TotalCharges.replace(r"^\s*$", float("nan"), regex=True), errors="raise"
    )
    return df.drop(columns=["customerID", "Churn"]), df.Churn.eq("Yes").astype(int)


def split_data(X, y):
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
