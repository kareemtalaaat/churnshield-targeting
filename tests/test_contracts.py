"""Contract tests for the ChurnShield repository: python -m tests.test_contracts

These are cheap checks on the promises the project makes to a reader: the generator's range, the
feature exclusion, the split overlap, the break-even arithmetic, the call list's ordering, the
evidence files, and the fact that the documents are built from the evidence. They run in CI before
the pipeline and again after it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import COST_FN, COST_FP, DATA, FIG, OUT  # noqa: E402
from src.features import EXCLUDED, FEATURES  # noqa: E402

CHECKS: list[str] = []


def check(name: str, condition: bool) -> None:
    CHECKS.append(name)
    if not condition:
        raise AssertionError(f"contract broken: {name}")


def main() -> None:
    table = pd.read_csv(DATA / "customers.csv")
    check("the table has 12,000 customers", len(table) == 12_000)
    check("the churn rate is inside the 15-30% band", 0.15 <= table["churn"].mean() <= 0.30)
    check("the churn label is binary", set(table["churn"].unique()) <= {0, 1})
    check("no customer id repeats", table["customer_id"].is_unique)

    check("the protected attribute is not a feature", "age_group" not in FEATURES)
    check("the identifier is not a feature", "customer_id" not in FEATURES)
    check("the target is not a feature", "churn" not in FEATURES)
    check("the feature list has no duplicates", len(FEATURES) == len(set(FEATURES)))
    check("excluded columns are named", set(EXCLUDED) == {"customer_id", "age_group", "churn"})

    split = (OUT / "split_check.txt").read_text(encoding="utf-8")
    check("the split check reports zero shared ids", "overlaps across the three splits: 0" in split)

    summary = json.loads((OUT / "threshold_summary.json").read_text(encoding="utf-8"))
    check("the break-even probability is the cost ratio",
          abs(summary["break_even_probability"] - COST_FP / (COST_FN + COST_FP)) < 1e-12)

    listing = pd.read_csv(ROOT / "retention_call_list.csv")
    check("the call list is not empty", len(listing) > 0)
    check("the call list is sorted by probability",
          listing["churn_probability"].is_monotonic_decreasing)
    check("the call list carries what the caller needs",
          {"customer_id", "contract", "tenure_months", "churn_probability"} <= set(listing.columns))

    metrics = json.loads((OUT / "test_metrics.json").read_text(encoding="utf-8"))
    check("the test PR-AUC beats a constant score",
          metrics["pr_auc"] > metrics["constant_score_pr_auc"])
    check("the rule calls fewer customers than the test set", metrics["n_called"] <= metrics["n"])

    shap_check = json.loads((OUT / "shap_check.json").read_text(encoding="utf-8"))
    check("the SHAP values add up to the model margin", shap_check["passed"])

    figures = ["churn_by_contract.png", "cost_curve_oof.png", "lift_by_decile.png",
               "reliability_diagram.png", "fairness_selection_rate.png",
               "permutation_pr_auc.png", "shap_bar.png", "shap_beeswarm.png",
               "shap_waterfall_highest_risk.png", "shap_waterfall_middle_risk.png",
               "shap_waterfall_missed_churner.png"]
    missing = [name for name in figures if not (FIG / name).exists()]
    check(f"every figure exists (missing: {missing})", not missing)

    documents = ["README.md", "data_card.md", "model_selection_report.md",
                 "error_analysis_notes.md", "ai_review_log.md", "EXPLAIN_YOUR_WORK.md", "PLAN.md",
                 "requirements.txt"]
    absent = [name for name in documents if not (ROOT / name).exists()]
    check(f"every document exists (missing: {absent})", not absent)

    from src import report_numbers
    check("the documents match the evidence", report_numbers.check())

    print(f"{len(CHECKS)} contracts hold")


if __name__ == "__main__":
    main()
