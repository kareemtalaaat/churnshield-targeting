"""Fixed settings for ChurnShield."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
FIG = ROOT / "figures"

SEED = 42
N_CUSTOMERS = 10_000
COST_FN = 600.0                                                
COST_FP = 60.0                                                                  
AGE_GROUPS = ["18-30", "31-50", "51+"]
REGIONS = ["Cairo", "Alexandria", "Delta", "Upper Egypt"]
PLANS = ["prepaid", "postpaid"]
CONTRACTS = ["month-to-month", "one-year", "two-year"]
TEST_SIZE = 0.20
VAL_SIZE = 0.20
N_FOLDS = 5
