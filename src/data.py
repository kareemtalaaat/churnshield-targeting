"""Load the customer table, define the features and make the three-way split. age_group is never a feature. It travels beside every split so the fairness check and the segment analysis can use it, and it is the one column this project is careful never to let the model see."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA, SEED, TEST_SIZE, VAL_SIZE

TARGET = "churn"
ID = "customer_id"
GROUP = "age_group"
CATEGORICAL = ["region", "plan_type", "contract"]
NUMERIC = [
    "tenure_months",
    "monthly_charges",
    "data_usage_gb",
    "support_calls_90d",
    "late_payments_6m",
    "random_noise",
]
FEATURES = CATEGORICAL + NUMERIC


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA / "customers.csv")
    assert GROUP not in FEATURES, "age_group must never be a model feature"
    return df


def split(df: pd.DataFrame):
    """60% train, 20% validation, 20% test, stratified on churn, seed 42."""
    train_val, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED
    )
    val_share = VAL_SIZE / (1 - TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_share, stratify=train_val[TARGET], random_state=SEED
    )
    id_sets = [set(part[ID]) for part in (train, val, test)]
    assert not (id_sets[0] & id_sets[1]), "customer_id overlap between train and validation"
    assert not (id_sets[0] & id_sets[2]), "customer_id overlap between train and test"
    assert not (id_sets[1] & id_sets[2]), "customer_id overlap between validation and test"
    print(f"customer_id overlap check: 0 shared ids across the three splits "
          f"({len(id_sets[0])} / {len(id_sets[1])} / {len(id_sets[2])})")
    for name, part in (("train", train), ("val", val), ("test", test)):
        print(f"{name:5s} n={len(part):5,} churn rate={part[TARGET].mean():.3%}")
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
