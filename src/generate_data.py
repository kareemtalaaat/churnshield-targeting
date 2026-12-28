"""Seeded synthetic telecom customer table for ChurnShield: 10,000 customers, seed 42.

The brief fixes the size, the seed and the column set, so all three are exactly as specified. The
churn rule is written down here, in data_card.md and in PLAN.md before the first fit: risk rises
with month-to-month contracts, support calls, late payments and monthly charges, and falls with
tenure and longer contracts. One segment, prepaid customers, carries a weaker and noisier signal on
purpose, so the segment error analysis has something real to find.

    python -m src.generate_data
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import AGE_GROUPS, CONTRACTS, DATA, N_CUSTOMERS, PLANS, REGIONS, SEED

CHURN_RULE = {
    "intercept": -1.85,
    "month_to_month": 1.05,
    "one_year": 0.38,
    "tenure_slope": -0.030,      # per month of tenure
    "support_call": 0.22,        # per call in the last 90 days
    "late_payment": 0.26,        # per late payment in the last 6 months
    "charges_centre": 200.0,
    "charges_slope": 0.0032,     # per EGP above the centre
    "prepaid_scale": 0.55,       # the prepaid segment's signal is weaker
    "prepaid_noise": 0.90,       # and noisier
}


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def build() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    n = N_CUSTOMERS

    age_group = rng.choice(AGE_GROUPS, size=n, p=[0.30, 0.42, 0.28])
    region = rng.choice(REGIONS, size=n, p=[0.40, 0.22, 0.24, 0.14])

    # Design choice 1: age_group is correlated with plan_type and with data usage, so a model that
    # never sees age can still learn a proxy for it.
    prepaid_probability = {"18-30": 0.75, "31-50": 0.55, "51+": 0.40}
    plan_type = np.array([
        rng.choice(PLANS, p=[prepaid_probability[age], 1 - prepaid_probability[age]])
        for age in age_group])

    usage_mean = {"18-30": 12.0, "31-50": 8.0, "51+": 4.0}
    data_usage_gb = np.array([
        max(0.2, rng.lognormal(mean=np.log(usage_mean[age]), sigma=0.45)) for age in age_group])
    data_usage_gb = np.round(data_usage_gb, 1)

    contract = rng.choice(CONTRACTS, size=n, p=[0.55, 0.27, 0.18])
    tenure_months = rng.integers(1, 73, size=n)

    # Monthly charges depend on the plan and the contract, as a real tariff would.
    base = np.where(plan_type == "prepaid", 95.0, 210.0)
    contract_uplift = np.where(contract == "two-year", -25.0,
                               np.where(contract == "one-year", -10.0, 0.0))
    monthly_charges = np.round(
        np.clip(base + contract_uplift + 4.2 * data_usage_gb + rng.normal(0, 18, n), 45.0, 900.0), 2)

    support_calls_90d = np.clip(rng.poisson(1.2, n), 0, 8)
    late_payments_6m = rng.choice([0, 1, 2, 3, 4, 5, 6], size=n,
                                  p=[0.52, 0.21, 0.12, 0.07, 0.04, 0.02, 0.02])
    random_noise = np.round(rng.normal(0, 1, n), 4)

    rule = CHURN_RULE
    logit = (rule["intercept"]
             + rule["month_to_month"] * (contract == "month-to-month")
             + rule["one_year"] * (contract == "one-year")
             + rule["tenure_slope"] * tenure_months
             + rule["support_call"] * support_calls_90d
             + rule["late_payment"] * late_payments_6m
             + rule["charges_slope"] * (monthly_charges - rule["charges_centre"]))
    # Design choice 3: the prepaid segment's signal is scaled down and made noisier.
    prepaid = plan_type == "prepaid"
    logit = np.where(prepaid,
                     rule["prepaid_scale"] * logit + rule["prepaid_noise"] * rng.normal(0, 1, n),
                     logit)
    probability = sigmoid(logit)
    churn = rng.binomial(1, probability)

    table = pd.DataFrame({
        "customer_id": np.arange(1, n + 1),
        "age_group": age_group,
        "region": region,
        "plan_type": plan_type,
        "contract": contract,
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges,
        "data_usage_gb": data_usage_gb,
        "support_calls_90d": support_calls_90d,
        "late_payments_6m": late_payments_6m,
        "random_noise": random_noise,
        "churn": churn,
    })

    rate = float(table["churn"].mean())
    assert 0.15 <= rate <= 0.30, f"churn rate {rate:.3f} is outside the 15% to 30% the brief requires"
    return table


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    table = build()
    table.to_csv(DATA / "customers.csv", index=False)
    print(f"wrote {DATA / 'customers.csv'} with {len(table):,} customers, "
          f"seed {SEED}, churn rate {table['churn'].mean():.3%}")
    print(table.head().to_string(index=False))


if __name__ == "__main__":
    main()
