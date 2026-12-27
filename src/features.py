"""Load the customer table, build the model matrix and make the three-way split.

Two columns never reach the model: `customer_id`, which is an identifier, and `age_group`, which is
the protected attribute the fairness section reports on. The encoding below is a fixed mapping, not
something fitted on the data, so it cannot leak; the only fitted preprocessing is the scaler inside
the linear pipeline.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import CONTRACT_ORDER, DATA, OUT, SEED, TEST_SIZE, VAL_SIZE

TARGET = "churn"
ID = "customer_id"
GROUP = "age_group"
EXCLUDED = [ID, GROUP, TARGET]

NUMERIC = [
    "tenure_months",
    "tenure_band",
    "monthly_fee_egp",
    "avg_monthly_gb",
    "fee_per_gb",
    "gb_per_person",
    "outage_minutes_90d",
    "outage_step",
    "outage_hours_per_month",
    "support_tickets_90d",
    "tickets_per_year",
    "household_size",
]
BINARY = ["autopay", "price_increase_6m", "price_shock"]
ORDINAL = ["contract_ord"]
REGION_DUMMIES = ["region_Delta", "region_Upper Egypt", "region_Canal", "region_Alexandria"]
PAYMENT_DUMMIES = ["payment_wallet", "payment_cash"]
FEATURES = NUMERIC + BINARY + ORDINAL + REGION_DUMMIES + PAYMENT_DUMMIES


def tenure_band(months: pd.Series) -> pd.Series:
    """Four ordered bands: first half year, up to eighteen months, up to three years, beyond."""
    return pd.cut(months, bins=[0, 6, 18, 36, 100], labels=False, include_lowest=True).astype(int)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """The model matrix, one row per customer, every column numeric."""
    frame = pd.DataFrame(index=df.index)
    frame["tenure_months"] = df["tenure_months"]
    frame["tenure_band"] = tenure_band(df["tenure_months"])
    frame["monthly_fee_egp"] = df["monthly_fee_egp"]
    frame["avg_monthly_gb"] = df["avg_monthly_gb"]
    frame["fee_per_gb"] = (df["monthly_fee_egp"] / (df["avg_monthly_gb"] + 1.0)).round(4)
    frame["gb_per_person"] = (df["avg_monthly_gb"] / df["household_size"]).round(3)
    frame["outage_minutes_90d"] = df["outage_minutes_90d"]
    frame["outage_step"] = (df["outage_minutes_90d"] > 240).astype(int)
    frame["outage_hours_per_month"] = (df["outage_minutes_90d"] / 3.0 / 60.0).round(3)
    frame["support_tickets_90d"] = df["support_tickets_90d"]
    frame["tickets_per_year"] = (df["support_tickets_90d"] * 4).astype(int)
    frame["household_size"] = df["household_size"]
    frame["autopay"] = df["autopay"].astype(int)
    frame["price_increase_6m"] = df["price_increase_6m"].astype(int)
    frame["price_shock"] = ((df["price_increase_6m"] == 1) & (df["tenure_months"] < 18)).astype(int)
    frame["contract_ord"] = df["contract"].map(CONTRACT_ORDER).astype(int)
    for name in REGION_DUMMIES:
        frame[name] = (df["region"] == name.replace("region_", "")).astype(int)
    frame["payment_wallet"] = (df["payment_method"] == "wallet").astype(int)
    frame["payment_cash"] = (df["payment_method"] == "cash").astype(int)
    return frame[FEATURES]


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA / "customers.csv")
    missing = [column for column in EXCLUDED if column not in df.columns]
    assert not missing, f"missing columns {missing}"
    assert GROUP not in FEATURES and ID not in FEATURES, "identifier or protected attribute leaked"
    return df


def split(df: pd.DataFrame):
    """60% train, 20% validation, 20% test, stratified on churn, seed 2026, drawn once."""
    matrix = build_features(df)
    train_val, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED
    )
    val_share = VAL_SIZE / (1 - TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_share, stratify=train_val[TARGET], random_state=SEED
    )
    train, val, test = (part.assign(**matrix.loc[part.index, FEATURES]) for part in (train, val, test))
    ids = [set(part[ID]) for part in (train, val, test)]
    assert not (ids[0] & ids[1]), "customer_id overlap between train and validation"
    assert not (ids[0] & ids[2]), "customer_id overlap between train and test"
    assert not (ids[1] & ids[2]), "customer_id overlap between validation and test"
    OUT.mkdir(exist_ok=True)
    lines = [
        "ChurnShield split check",
        f"rows in the table: {len(df):,}",
        f"customer_id overlaps across the three splits: {len(ids[0] & ids[1]) + len(ids[0] & ids[2]) + len(ids[1] & ids[2])}",
        "",
    ]
    for name, part in (("train", train), ("validation", val), ("test", test)):
        lines.append(f"{name:10s} n={len(part):5,} churn rate={part[TARGET].mean():.3%}")
    lines.append("")
    lines.append(f"features used: {len(FEATURES)}; excluded: {', '.join(EXCLUDED)}")
    (OUT / "split_check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
