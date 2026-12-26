"""Seeded synthetic telecom customer table for ChurnShield. 10,000 customers, seed 42. The churn label comes from the documented rule in PLAN.md: risk rises with month-to-month contracts, support calls, late payments and monthly charges, and falls with tenure and longer contracts. The prepaid segment carries a deliberately weaker and noisier signal. python -m src.generate_data"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (AGE_GROUPS, CONTRACTS, DATA, N_CUSTOMERS, PLANS, REGIONS, SEED)

CHURN_RULE = {
    "intercept": -2.78,
    "month_to_month": 1.55,
    "one_year": 0.55,
    "support_calls": 0.34,
    "late_payments": 0.42,
    "charges": 0.0038,
    "charge_center": 200.0,
    "tenure": -0.028,
    "tenure_center": 24.0,
    "prepaid_intercept": -1.98,
    "prepaid_scale": 0.45,
    "prepaid_noise": 0.7,
}

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def build() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    n = N_CUSTOMERS

    age_group = rng.choice(AGE_GROUPS, size=n, p=[0.30, 0.45, 0.25])
    region = rng.choice(REGIONS, size=n, p=[0.38, 0.22, 0.24, 0.16])

                                                                             
    prepaid_p = np.select(
        [age_group == "18-30", age_group == "31-50"], [0.82, 0.52], default=0.34
    )
    plan_type = np.where(rng.random(n) < prepaid_p, "prepaid", "postpaid")

                                                               
    p_m2m = np.where(plan_type == "postpaid", 0.34, 0.72)
    p_one_year = np.where(plan_type == "postpaid", 0.31, 0.20)
    u = rng.random(n)
    contract = np.where(
        u < p_m2m, "month-to-month", np.where(u < p_m2m + p_one_year, "one-year", "two-year")
    )

    tenure_mean = np.select(
        [contract == "two-year", contract == "one-year"], [42.0, 30.0], default=16.0
    )
    tenure_months = np.clip(rng.gamma(shape=2.0, scale=tenure_mean / 2.0, size=n), 1, 72).round()

    base_charge = np.where(plan_type == "postpaid", 260.0, 95.0)
    monthly_charges = np.clip(rng.normal(base_charge, base_charge * 0.22), 25, 900).round(2)

    usage_base = np.where(plan_type == "postpaid", 38.0, 9.0)
    usage_base = usage_base * np.where(age_group == "18-30", 1.35, 1.0)
    data_usage_gb = np.clip(rng.gamma(shape=2.2, scale=usage_base / 2.2, size=n), 0, 400).round(1)

    support_rate = np.select(
        [contract == "month-to-month", contract == "one-year"], [1.5, 0.8], default=0.45
    )
    support_calls_90d = rng.poisson(support_rate)

    late_rate = np.select(
        [contract == "month-to-month", contract == "one-year"], [1.3, 0.6], default=0.25
    )
    late_payments_6m = np.clip(rng.poisson(late_rate), 0, 6)

    random_noise = rng.normal(0, 1, n).round(3)

                                                                          
    logit = (
        CHURN_RULE["intercept"]
        + CHURN_RULE["month_to_month"] * (contract == "month-to-month")
        + CHURN_RULE["one_year"] * (contract == "one-year")
        + CHURN_RULE["support_calls"] * support_calls_90d
        + CHURN_RULE["late_payments"] * late_payments_6m
        + CHURN_RULE["charges"] * (monthly_charges - CHURN_RULE["charge_center"])
        + CHURN_RULE["tenure"] * (tenure_months - CHURN_RULE["tenure_center"])
    )
                                                                                         
    prepaid = plan_type == "prepaid"
    prepaid_logit = (CHURN_RULE["prepaid_intercept"]
                     + CHURN_RULE["prepaid_scale"] * (logit - CHURN_RULE["intercept"])
                     + CHURN_RULE["prepaid_noise"] * rng.normal(0, 1, n))
    logit = np.where(prepaid, prepaid_logit, logit)

    p = sigmoid(logit)
    churn = (rng.random(n) < p).astype(int)

    return pd.DataFrame(
        {
            "customer_id": [f"C{i:05d}" for i in range(1, n + 1)],
            "age_group": age_group,
            "region": region,
            "plan_type": plan_type,
            "contract": contract,
            "tenure_months": tenure_months.astype(int),
            "monthly_charges": monthly_charges,
            "data_usage_gb": data_usage_gb,
            "support_calls_90d": support_calls_90d,
            "late_payments_6m": late_payments_6m,
            "random_noise": random_noise,
            "churn": churn,
        }
    )


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    df = build()
    df.to_csv(DATA / "customers.csv", index=False)
    rate = df["churn"].mean()
    print(f"wrote {DATA / 'customers.csv'} rows={len(df):,} churn rate={rate:.3%}")
    print("\nchurn by age group (proxy check):")
    print(df.groupby("age_group")["churn"].agg(["mean", "size"]).round(3).to_string())
    print("\nchurn by plan type (weaker-signal segment):")
    print(df.groupby("plan_type")["churn"].agg(["mean", "size"]).round(3).to_string())
    assert 0.15 <= rate <= 0.30, f"churn rate {rate:.3f} outside the required 15-30%"


if __name__ == "__main__":
    main()
