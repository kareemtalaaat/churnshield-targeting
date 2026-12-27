"""Seeded synthetic telecom customer table for ChurnShield: 12,000 customers, seed 2026.

The churn mechanism is a hazard-style rule written down in data_card.md and in PLAN.md before
the first fit: contract length and tenure set the baseline risk, a recent price rise hits hardest
inside the first eighteen months, a long outage adds a step rather than a slope, support tickets
only move the risk when autopay is off, and a fixed share of customers leaves for reasons the
table cannot record. python -m src.generate_data
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (AGE_GROUPS, CONTRACTS, DATA, N_CUSTOMERS, PAYMENT_METHODS, REGIONS, SEED)

CHURN_RULE = {
    "intercept": -3.15,
    "monthly_contract": 1.10,
    "annual_contract": 0.35,
    "tenure_centre": 30.0,
    "tenure_slope": -0.035,
    "no_autopay": 0.28,
    "price_shock": 0.65,
    "price_rise": 0.18,
    "outage_step": 0.95,
    "outage_minutes_per_hour": 0.08,
    "tickets_without_autopay": 0.26,
    "fee_centre": 220.0,
    "fee_slope": 0.0030,
    "household_slope": 0.16,
    "cash_payment": 0.18,
    "outage_step_minutes": 240,
    "price_shock_tenure": 18,
    "silent_share": 0.10,
    "silent_rate": 0.50,
    "sticky_tenure": 24,
    "sticky_cap": -2.6,
}

OUTAGE_STEP = 240
PRICE_SHOCK_TENURE = 18


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def build() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    n = N_CUSTOMERS

    age_group = rng.choice(AGE_GROUPS, size=n, p=[0.27, 0.41, 0.32])
    region = rng.choice(REGIONS, size=n, p=[0.40, 0.20, 0.22, 0.12, 0.06])
    household_size = np.clip(rng.poisson(3.1, n), 1, 6)

    p_monthly = np.select([age_group == "18-29", age_group == "30-44"], [0.58, 0.40], default=0.24)
    p_monthly = p_monthly + 0.02 * (household_size - 3)
    u = rng.random(n)
    p_annual = 0.30
    contract = np.where(
        u < p_monthly, "monthly",
        np.where(u < p_monthly + p_annual, "annual", "two-year"),
    )

    p_autopay = np.select(
        [contract == "two-year", contract == "annual"], [0.90, 0.72], default=0.34
    )
    autopay = (rng.random(n) < p_autopay).astype(int)

    cash_p = np.where(autopay == 1, 0.08, 0.46)
    wallet_p = np.where(autopay == 1, 0.22, 0.26)
    draw = rng.random(n)
    payment_method = np.where(
        draw < cash_p, "cash", np.where(draw < cash_p + wallet_p, "wallet", "card")
    )

    tenure_scale = np.select(
        [contract == "two-year", contract == "annual"], [34.0, 24.0], default=13.0
    )
    tenure_months = np.clip(rng.gamma(shape=2.4, scale=tenure_scale / 2.4, size=n), 1, 84)
    tenure_months = tenure_months.round().astype(int)

    fee_base = np.select(
        [contract == "two-year", contract == "annual"], [205.0, 235.0], default=265.0
    )
    fee_base = fee_base + 18.0 * (household_size - 2)
    monthly_fee_egp = np.clip(rng.normal(fee_base, fee_base * 0.16), 60, 900).round(2)

    usage_base = 6.0 + 3.4 * household_size + np.where(age_group == "18-29", 6.0, 0.0)
    avg_monthly_gb = np.clip(rng.gamma(shape=2.0, scale=usage_base / 2.0, size=n), 0.2, 260).round(1)

    outage_scale = pd.Series(region).map(
        {"Greater Cairo": 55.0, "Alexandria": 70.0, "Delta": 95.0, "Upper Egypt": 120.0, "Canal": 80.0}
    ).to_numpy()
    outage_minutes_90d = np.clip(rng.gamma(shape=1.6, scale=outage_scale / 1.6, size=n), 0, 1400).round()
    outage_minutes_90d = outage_minutes_90d.astype(int)

    ticket_rate = 0.25 + outage_minutes_90d / 320.0 + np.where(autopay == 0, 0.25, 0.0)
    support_tickets_90d = rng.poisson(ticket_rate)

    price_rise_p = np.select(
        [contract == "monthly", contract == "annual"], [0.34, 0.22], default=0.09
    )
    price_increase_6m = (rng.random(n) < price_rise_p).astype(int)

    price_shock = ((price_increase_6m == 1) & (tenure_months < PRICE_SHOCK_TENURE)).astype(int)
    outage_flag = (outage_minutes_90d > OUTAGE_STEP).astype(int)

    z = (
        CHURN_RULE["intercept"]
        + CHURN_RULE["monthly_contract"] * (contract == "monthly")
        + CHURN_RULE["annual_contract"] * (contract == "annual")
        + CHURN_RULE["tenure_slope"] * (tenure_months - CHURN_RULE["tenure_centre"])
        + CHURN_RULE["no_autopay"] * (autopay == 0)
        + CHURN_RULE["price_shock"] * price_shock
        + CHURN_RULE["price_rise"] * price_increase_6m
        + CHURN_RULE["outage_step"] * outage_flag
        + CHURN_RULE["outage_minutes_per_hour"] * outage_minutes_90d / 60.0
        + CHURN_RULE["tickets_without_autopay"] * support_tickets_90d * (autopay == 0)
        + CHURN_RULE["fee_slope"] * (monthly_fee_egp - CHURN_RULE["fee_centre"])
        + CHURN_RULE["household_slope"] * (household_size - 2)
        + CHURN_RULE["cash_payment"] * (payment_method == "cash")
    )
    sticky = (contract == "two-year") & (tenure_months >= CHURN_RULE["sticky_tenure"])
    z = np.where(sticky, np.minimum(z, CHURN_RULE["sticky_cap"]), z)

    p = sigmoid(z)
    churn = (rng.random(n) < p).astype(int)

    silent = rng.random(n) < CHURN_RULE["silent_share"]
    silent_churn = (rng.random(n) < CHURN_RULE["silent_rate"]).astype(int)
    churn = np.where(silent, silent_churn, churn).astype(int)

    return pd.DataFrame(
        {
            "customer_id": [f"NC-{i:06d}" for i in range(1, n + 1)],
            "age_group": age_group,
            "region": region,
            "household_size": household_size.astype(int),
            "contract": contract,
            "autopay": autopay,
            "payment_method": payment_method,
            "tenure_months": tenure_months,
            "monthly_fee_egp": monthly_fee_egp,
            "avg_monthly_gb": avg_monthly_gb,
            "outage_minutes_90d": outage_minutes_90d,
            "support_tickets_90d": support_tickets_90d,
            "price_increase_6m": price_increase_6m,
            "churn": churn,
        }
    )


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    df = build()
    df.to_csv(DATA / "customers.csv", index=False)
    rate = df["churn"].mean()
    print(f"wrote {DATA / 'customers.csv'} rows={len(df):,} churn rate={rate:.3%}")
    print("\nchurn by contract:")
    print(df.groupby("contract")["churn"].agg(["mean", "size"]).round(3).to_string())
    print("\nchurn by price shock and outage step:")
    shock = (df["price_increase_6m"] == 1) & (df["tenure_months"] < PRICE_SHOCK_TENURE)
    print(df.assign(price_shock=shock, outage_step=df["outage_minutes_90d"] > OUTAGE_STEP)
          .groupby(["price_shock", "outage_step"])["churn"].agg(["mean", "size"]).round(3).to_string())
    assert 0.15 <= rate <= 0.30, f"churn rate {rate:.3f} outside the required 15-30%"


if __name__ == "__main__":
    main()
