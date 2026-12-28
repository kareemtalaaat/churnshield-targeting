"""Contract tests for ChurnShield: `python -m pytest tests -q`.

These check the promises the repository makes to a reader, and they fail loudly when one breaks: the
data's shape and label, the feature exclusions, the split's counts and shares and the absence of a
shared customer between splits, the break-even arithmetic, the call list's ordering, the evidence
files, the tie rule that freezes the model, and the fact that the figures and the documents are built
from the outputs rather than from someone's memory.

The round-9 review's complaint was that this file collected nothing under pytest - it was a script
with a `main()` - so the checks now exist as tests, each one able to fail on its own.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import features, models  # noqa: E402
from src.config import COST_FN, COST_FP, DATA, FIG, N_CUSTOMERS, OUT, TEST_SIZE, VAL_SIZE  # noqa: E402
from src.features import EXCLUDED, FEATURES  # noqa: E402

FIGURES = {
    "churn_by_contract.png": "calibration_by_contract.csv",
    "cost_curve_oof.png": "cost_band.csv",
    "lift_by_decile.png": "lift_deciles.csv",
    "reliability_diagram.png": "calibration_val.csv",
    "fairness_selection_rate.png": "fairness_by_age.csv",
    "permutation_pr_auc.png": "permutation_importance.csv",
    "shap_bar.png": "shap_summary.csv",
    "shap_beeswarm.png": "shap_summary.csv",
    "shap_waterfall_highest_risk.png": "shap_waterfall_customers.csv",
    "shap_waterfall_middle_risk.png": "shap_waterfall_customers.csv",
    "shap_waterfall_missed_churner.png": "shap_waterfall_customers.csv",
}


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    frame = pd.read_csv(DATA / "customers.csv")
    assert features.build_features is not None
    return frame


@pytest.fixture(scope="module")
def splits(table):
    return features.split(table)


# --- the data ------------------------------------------------------------------------------------

def test_table_has_the_row_count_the_brief_fixes(table):
    assert len(table) == N_CUSTOMERS


def test_churn_label_is_binary_and_inside_the_stated_band(table):
    assert set(table["churn"].unique()) <= {0, 1}
    assert 0.15 <= table["churn"].mean() <= 0.30


def test_no_customer_id_repeats(table):
    assert table["customer_id"].is_unique


# --- the features --------------------------------------------------------------------------------

def test_identifier_protected_attribute_and_target_are_not_features():
    assert "customer_id" not in FEATURES
    assert "age_group" not in FEATURES
    assert "churn" not in FEATURES


def test_feature_list_has_no_duplicates():
    assert len(FEATURES) == len(set(FEATURES))


def test_excluded_columns_are_exactly_the_three():
    assert set(EXCLUDED) == {"customer_id", "age_group", "churn"}


# --- the split -----------------------------------------------------------------------------------

def test_split_has_the_configured_counts(splits):
    train, val, test = splits
    assert len(train) == int(round(N_CUSTOMERS * (1 - TEST_SIZE - VAL_SIZE)))
    assert len(val) == int(round(N_CUSTOMERS * VAL_SIZE))
    assert len(test) == int(round(N_CUSTOMERS * TEST_SIZE))


def test_no_customer_is_in_two_splits(splits):
    train, val, test = splits
    ids = [set(part["customer_id"]) for part in (train, val, test)]
    assert not (ids[0] & ids[1])
    assert not (ids[0] & ids[2])
    assert not (ids[1] & ids[2])


def test_every_customer_is_in_exactly_one_split(table, splits):
    train, val, test = splits
    covered = set().union(*(set(part["customer_id"]) for part in (train, val, test)))
    assert covered == set(table["customer_id"])
    assert sum(len(part) for part in (train, val, test)) == len(table)


def test_split_is_stratified_on_the_target(splits):
    train, val, test = splits
    overall = pd.concat([train, val, test])["churn"].mean()
    for part in (train, val, test):
        assert abs(part["churn"].mean() - overall) < 0.01


def test_split_check_file_describes_the_data_it_was_written_from(table, splits):
    """The round-8 defect: a stale split_check.txt described a table that no longer existed."""
    train, val, test = splits
    text = (OUT / "split_check.txt").read_text(encoding="utf-8")
    rows = int(re.search(r"rows in the table: ([\d,]+)", text).group(1).replace(",", ""))
    assert rows == len(table)
    assert "overlaps across the three splits: 0" in text
    covered, total = re.search(r"customers covered by the three splits: ([\d,]+) of ([\d,]+)",
                               text).groups()
    assert int(covered.replace(",", "")) == int(total.replace(",", "")) == len(table)
    for name, part in (("train", train), ("validation", val), ("test", test)):
        line = re.search(rf"{name}\s+n=([\d,]+)", text)
        assert line, f"the split check has no line for {name}"
        assert int(line.group(1).replace(",", "")) == len(part)


# --- the arithmetic the policy rests on ----------------------------------------------------------

def test_break_even_probability_is_the_cost_ratio():
    summary = json.loads((OUT / "threshold_summary.json").read_text(encoding="utf-8"))
    assert abs(summary["break_even_probability"] - COST_FP / (COST_FN + COST_FP)) < 1e-12


def test_call_list_is_sorted_and_carries_what_the_caller_needs():
    listing = pd.read_csv(ROOT / "retention_call_list.csv")
    assert len(listing) > 0
    assert listing["churn_probability"].is_monotonic_decreasing
    assert {"customer_id", "contract", "tenure_months", "churn_probability"} <= set(listing.columns)


def test_test_metrics_beat_a_constant_score():
    metrics = json.loads((OUT / "test_metrics.json").read_text(encoding="utf-8"))
    assert metrics["pr_auc"] > metrics["constant_score_pr_auc"]
    assert metrics["n_called"] <= metrics["n"]


def test_shap_values_add_up_to_the_model_margin():
    shap_check = json.loads((OUT / "shap_check.json").read_text(encoding="utf-8"))
    assert shap_check["passed"]


# --- the tie rule that freezes the model ---------------------------------------------------------

def test_paired_comparison_reports_a_gap_inside_fold_noise_as_noise():
    rows = [
        {"model": "a", "fold_pr_auc": json.dumps([0.40, 0.39, 0.41, 0.40, 0.40])},
        {"model": "b", "fold_pr_auc": json.dumps([0.395, 0.392, 0.402, 0.398, 0.401])},
    ]
    paired = models.paired_comparison(rows, ["a", "b"]).iloc[0]
    assert paired["inside_fold_noise"]
    assert paired["sd_fold_difference"] > abs(paired["mean_fold_difference"])


def test_paired_comparison_separates_a_real_lead():
    rows = [
        {"model": "a", "fold_pr_auc": json.dumps([0.50, 0.51, 0.49, 0.50, 0.51])},
        {"model": "b", "fold_pr_auc": json.dumps([0.40, 0.41, 0.39, 0.40, 0.41])},
    ]
    paired = models.paired_comparison(rows, ["a", "b"]).iloc[0]
    assert not paired["inside_fold_noise"]
    assert paired["folds_favouring_a"] == 5


def test_rule_takes_a_clear_leader():
    # The recorded gap is negative: the logistic model is ahead by 0.0184 against a 0.0087 spread.
    winner, reason = models.choose_winner(difference=-0.0184, spread=0.0087)
    assert winner == "logistic_elasticnet"
    assert "wider than" in reason


def test_rule_breaks_a_tie_towards_the_simpler_model():
    winner, reason = models.choose_winner(difference=0.0011, spread=0.0087)
    assert winner == "logistic_elasticnet"
    assert "wins the tie" in reason


def test_rule_follows_a_boosted_lead_when_it_is_real():
    winner, _ = models.choose_winner(difference=0.0300, spread=0.0087)
    assert winner == "lightgbm"


def test_the_recorded_selection_is_what_the_rule_gives_on_the_recorded_numbers():
    """A drift check on the frozen decision: rerun the rule on the saved evidence, same answer."""
    selection = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    paired = pd.read_csv(OUT / "model_paired_comparison.csv")
    row = paired.iloc[0]
    winner, reason = models.choose_winner(float(row["mean_fold_difference"]),
                                          float(row["sd_fold_difference"]))
    assert winner == selection["winner"]
    assert abs(selection["paired_fold_spread"] - float(row["sd_fold_difference"])) < 1e-9
    assert f"{abs(float(row['mean_fold_difference'])):.4f}" in reason


# --- the figures and the documents are built from the outputs ------------------------------------

@pytest.mark.parametrize("name", sorted(FIGURES))
def test_every_figure_exists_and_is_a_png(name):
    path = FIG / name
    assert path.exists(), f"{name} is missing"
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", f"{name} is not a PNG"
    assert path.stat().st_size > 5_000, f"{name} is too small to be a real figure"


@pytest.mark.parametrize("name,source", sorted(FIGURES.items()))
def test_every_figure_has_its_source_table(name, source):
    path = OUT / source
    assert path.exists(), f"{name} is drawn from {source}, which does not exist"
    frame = pd.read_csv(path)
    assert len(frame) > 0, f"{source} is empty, so {name} would be drawn from nothing"
    assert frame.shape[1] > 1, f"{source} has no columns to plot"


def test_every_document_exists():
    documents = ["README.md", "data_card.md", "model_selection_report.md", "error_analysis_notes.md",
                 "ai_review_log.md", "EXPLAIN_YOUR_WORK.md", "PLAN.md", "CHECKLIST.md",
                 "requirements.txt"]
    missing = [name for name in documents if not (ROOT / name).exists()]
    assert not missing, f"missing documents: {missing}"


def test_documents_match_the_evidence():
    from src import report_numbers
    assert report_numbers.check()
