"""Fixed settings for ChurnShield. Everything a reader would want to change lives here."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
FIG = ROOT / "figures"

SEED = 42  # the brief fixes the seed
N_CUSTOMERS = 10_000  # the brief fixes the row count

COST_FN = 600.0
COST_FP = 60.0
BREAK_EVEN = COST_FP / (COST_FN + COST_FP)

AGE_GROUPS = ["18-30", "31-50", "51+"]
REGIONS = ["Cairo", "Alexandria", "Delta", "Upper Egypt"]
CONTRACTS = ["month-to-month", "one-year", "two-year"]
CONTRACT_ORDER = {"month-to-month": 0, "one-year": 1, "two-year": 2}
PLANS = ["prepaid", "postpaid"]

CAPACITY_BUDGETS = [300, 600, 1200]
COST_SENSITIVITY_FN = [300.0, 600.0, 1200.0]  # the brief names 300 and 1200

TEST_SIZE = 0.20
VAL_SIZE = 0.20
N_FOLDS = 5
BOOTSTRAP_ROUNDS = 300
