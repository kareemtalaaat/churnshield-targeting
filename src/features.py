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


def write_split_check(df: pd.DataFrame, train: pd.DataFrame, val: pd.DataFrame,
                      test: pd.DataFrame, path) -> dict:
    """Write outputs/split_check.txt from the table this run actually split, and refuse to write a
    check that disagrees with the data.

    The round-8 review found this file describing a 12,000-row table while the data had 10,000 rows:
    nothing in the pipeline regenerated it, so a stale file from an earlier build was read by the
    report and its figures were carried into the documents. The assertions below are the fix - a
    check that cannot describe the wrong table, because it refuses to run on one.
    """
    from src.config import N_CUSTOMERS, SEED, TEST_SIZE, VAL_SIZE

    n = len(df)
    assert n == N_CUSTOMERS, (
        f"the table has {n:,} rows but config.N_CUSTOMERS is {N_CUSTOMERS:,}; the split check "
        f"refuses to describe a table that is not the one the brief specifies"
    )
    expected = {"train": 1 - TEST_SIZE - VAL_SIZE, "validation": VAL_SIZE, "test": TEST_SIZE}
    for name, part in (("train", train), ("validation", val), ("test", test)):
        want = round(N_CUSTOMERS * expected[name])
        assert abs(len(part) - want) <= 1, (
            f"{name} has {len(part):,} rows, expected about {want:,} for a "
            f"{expected[name]:.0%} share of {N_CUSTOMERS:,}"
        )
    ids = [set(part["customer_id"]) for part in (train, val, test)]
    overlaps = (len(ids[0] & ids[1]) + len(ids[0] & ids[2]) + len(ids[1] & ids[2]))
    covered = len(ids[0] | ids[1] | ids[2])
    assert overlaps == 0, f"{overlaps} customer ids appear in more than one split"
    assert covered == n, f"the three splits cover {covered:,} of {n:,} customers"

    lines = [
        "ChurnShield split check",
        f"rows in the table: {n:,}",
        f"seed: {SEED}",
        f"customer_id overlaps across the three splits: {overlaps}",
        f"customers covered by the three splits: {covered:,} of {n:,}",
        "",
    ]
    for name, part in (("train", train), ("validation", val), ("test", test)):
        lines.append(f"{name:<10} n={len(part):,} churn rate={part[TARGET].mean():.3%}")
    lines += [
        "",
        f"features used: {len([c for c in df.columns if c not in (ID, 'age_group', TARGET)])}; "
        f"excluded: {ID}, age_group, {TARGET}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"rows": n, "overlaps": overlaps, "covered": covered}
