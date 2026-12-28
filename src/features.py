"""Load the customer table, build the model matrix and make the three-way split.

Two columns never reach the model: `customer_id`, which is an identifier, and `age_group`, which is
the protected attribute the fairness section reports on. Every encoding below is a fixed mapping,
not something fitted on the data, so it cannot leak; the only fitted preprocessing is the scaler
inside the linear pipeline.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import CONTRACT_ORDER, DATA, OUT, SEED, TEST_SIZE, VAL_SIZE

TARGET = "churn"
ID = "customer_id"
GROUP = "age_group"
EXCLUDED = [ID, GROUP, TARGET]

NUMERIC = ["tenure_months", "tenure_band", "monthly_charges", "data_usage_gb",
           "support_calls_90d", "late_payments_6m", "random_noise"]
ORDINAL = ["contract_ord"]
PLAN_DUMMIES = ["plan_postpaid"]
REGION_DUMMIES = ["region_Alexandria", "region_Delta", "region_Upper Egypt"]
FEATURES = NUMERIC + ORDINAL + PLAN_DUMMIES + REGION_DUMMIES


def tenure_band(months: pd.Series) -> pd.Series:
    """Three ordered bands over the brief's 1 to 72 month range: first year, up to three, beyond."""
    return pd.cut(months, bins=[0, 12, 36, 72], labels=False, include_lowest=True).astype(int)


TENURE_BAND_NAMES = {0: "1-12 months", 1: "13-36 months", 2: "37-72 months"}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """The model matrix, one row per customer, every column numeric."""
    frame = pd.DataFrame(index=df.index)
    frame["tenure_months"] = df["tenure_months"]
    frame["tenure_band"] = tenure_band(df["tenure_months"])
    frame["tenure_band_name"] = frame["tenure_band"].map(TENURE_BAND_NAMES)
    frame["monthly_charges"] = df["monthly_charges"]
    frame["data_usage_gb"] = df["data_usage_gb"]
    frame["support_calls_90d"] = df["support_calls_90d"]
    frame["late_payments_6m"] = df["late_payments_6m"]
    frame["random_noise"] = df["random_noise"]
    frame["contract_ord"] = df["contract"].map(CONTRACT_ORDER).astype(int)
    frame["plan_postpaid"] = (df["plan_type"] == "postpaid").astype(int)
    for name in REGION_DUMMIES:
        frame[name] = (df["region"] == name.replace("region_", "")).astype(int)
    return frame[FEATURES]


def load() -> pd.DataFrame:
    """The customer table with the model matrix attached, so `frame[FEATURES]` is always available."""
    df = pd.read_csv(DATA / "customers.csv")
    missing = [column for column in EXCLUDED if column not in df.columns]
    assert not missing, f"missing columns {missing}"
    assert GROUP not in FEATURES and ID not in FEATURES, "identifier or protected attribute leaked"
    matrix = build_features(df)
    for column in matrix.columns:
        if column not in df.columns:
            df[column] = matrix[column]
    return df


def split(df: pd.DataFrame):
    """One stratified 60/20/20 split, fixed seed, with age_group and the categoricals kept."""
    train, rest = train_test_split(df, test_size=TEST_SIZE + VAL_SIZE, stratify=df[TARGET],
                                   random_state=SEED)
    val, test = train_test_split(rest, test_size=TEST_SIZE / (TEST_SIZE + VAL_SIZE),
                                 stratify=rest[TARGET], random_state=SEED)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
