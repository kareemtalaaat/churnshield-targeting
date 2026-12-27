"""Fixed settings for ChurnShield. Everything a reader would want to change lives here."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
FIG = ROOT / "figures"

SEED = 2026
N_CUSTOMERS = 12_000

COST_FN = 600.0
COST_FP = 60.0
BREAK_EVEN = COST_FP / (COST_FN + COST_FP)

AGE_GROUPS = ["18-29", "30-44", "45+"]
REGIONS = ["Greater Cairo", "Alexandria", "Delta", "Upper Egypt", "Canal"]
CONTRACTS = ["monthly", "annual", "two-year"]
CONTRACT_ORDER = {"monthly": 0, "annual": 1, "two-year": 2}
PAYMENT_METHODS = ["card", "wallet", "cash"]

CAPACITY_BUDGETS = [300, 600, 1200]
COST_SENSITIVITY_FN = [400.0, 600.0, 800.0]

TEST_SIZE = 0.20
VAL_SIZE = 0.20
N_FOLDS = 5
BOOTSTRAP_ROUNDS = 300
