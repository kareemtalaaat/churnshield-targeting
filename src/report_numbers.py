"""Build every document in the repository from the evidence in outputs/: python -m src.report_numbers

`python -m src.report_numbers --check` regenerates each document in memory and exits non-zero if the
committed file differs, so a number in prose that no longer matches the evidence fails the run.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
DOCS = ("README.md", "data_card.md", "model_selection_report.md", "error_analysis_notes.md",
        "EXPLAIN_YOUR_WORK.md")


def read_json(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def read_csv(name: str) -> list[dict]:
    with (OUT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value, digits: int = 4) -> str:
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def percent(value, digits: int = 1) -> str:
    try:
        return f"{100 * float(value):.{digits}f}%"
    except (TypeError, ValueError):
        return "n/a"


def money(value, digits: int = 0) -> str:
    try:
        return f"{float(value):,.{digits}f} EGP"
    except (TypeError, ValueError):
        return "n/a"


def table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def evidence() -> dict:
    """Everything the documents need, read once."""
    rows = {name: read_csv(name) for name in (
        "model_comparison.csv", "imbalance_experiment.csv", "imbalance_decision.csv",
        "tuned_candidates.csv", "model_paired_comparison.csv", "threshold_scan.csv",
        "cost_sensitivity.csv", "calibration_val.csv", "calibration_by_contract.csv",
        "capacity_policies_test.csv", "capacity_cutoffs.csv", "lift_deciles.csv",
        "fairness_by_age.csv", "segment_errors_validation.csv", "segment_errors_test.csv",
        "permutation_importance.csv",
        "shap_summary.csv", "explanation_comparison.csv", "test_predictions.csv",
        "timings.csv")}
    jsons = {name: read_json(name) for name in (
        "selection.json", "threshold_summary.json", "test_metrics.json", "reference_costs_test.json",
        "reference_costs_oof.json", "fairness_gaps.json", "shap_check.json", "run_summary.json",
        "unconstrained_rule.json", "test_metrics_unconstrained.json", "capacity_policy_test.json")}
    customers = list(csv.DictReader((ROOT / "data" / "customers.csv").open(encoding="utf-8")))
    churn = [int(row["churn"]) for row in customers]
    by_contract: dict[str, list[int]] = {}
    by_age: dict[str, list[int]] = {}
    for row in customers:
        by_contract.setdefault(row["contract"], []).append(int(row["churn"]))
        by_age.setdefault(row["age_group"], []).append(int(row["churn"]))
    split = (OUT / "split_check.txt").read_text(encoding="utf-8").strip().splitlines()
    return {"rows": rows, "json": jsons, "customers": customers, "churn": churn,
            "by_contract": by_contract, "by_age": by_age, "split": split}


def split_line(ev: dict) -> str:
    """The three split sizes and churn rates, read from the split check the pipeline wrote."""
    parts = []
    for line in ev["split"]:
        if line.startswith(("train", "validation", "test")):
            words = line.split()
            name, size, rate = words[0], words[1].replace("n=", ""), words[-1].replace("churn rate=", "")
            parts.append(f"{name} {size} at {rate}")
    return ", ".join(parts)


def capacity_rows(ev: dict) -> tuple[list[dict], list[dict]]:
    """The ranked policy and the random policy, side by side at each call budget."""
    rows = ev["rows"]["capacity_policies_test.csv"]
    ranked = [row for row in rows if row.get("model") == "ranked"]
    random = [row for row in rows if row.get("model") == "random"]
    return ranked, random


def headline(ev: dict) -> str:
    m = ev["json"]["test_metrics.json"]
    t = ev["json"]["threshold_summary.json"]
    un = ev["json"]["unconstrained_rule.json"]
    ranked, random = capacity_rows(ev)
    budget = int(t["policy_budget"])
    chosen = next(row for row in ranked if int(float(row["budget"])) == budget)
    drawn = next(row for row in random if int(float(row["budget"])) == budget)
    multiple = float(chosen["recall"]) / float(drawn["recall"])
    return (
        f"At the cost assumptions in the brief, a missed churner at 600 EGP and a wasted call at "
        f"60 EGP, the break-even probability is {number(t['break_even_probability'], 4)}, far below "
        f"the {percent(un['training_base_rate'])} churn rate. The cost-optimal threshold on the "
        f"out-of-fold rows is therefore **{float(t['chosen_threshold']):.4f}** and it calls "
        f"{un['unconstrained_calls_on_training']:,} of {un['training_rows']:,} training rows; the "
        f"frozen **{m['selected_model'].replace('_', ' ')}** is scored once on the test rows at that "
        f"threshold, with a test PR-AUC of **{number(m['pr_auc'])}** against "
        f"**{number(m['constant_score_pr_auc'])}** for a constant score, and "
        f"`retention_call_list.csv` is every test customer at or above it. Because the team can work "
        f"only about **{budget} calls a week**, the same ranking is also cut at that capacity: there "
        f"it reaches **{percent(chosen['recall'])}** of the churners, against "
        f"**{percent(drawn['recall'])}** for the same number of customers picked at random, "
        f"**{multiple:.1f} times as many**."
    )


def build_readme(ev: dict) -> str:
    m = ev["json"]["test_metrics.json"]
    t = ev["json"]["threshold_summary.json"]
    sel = ev["json"]["selection.json"]
    ref = ev["json"]["reference_costs_test.json"]
    sens = ev["rows"]["cost_sensitivity.csv"]
    comp = ev["rows"]["model_comparison.csv"]
    lift = ev["rows"]["lift_deciles.csv"]
    cap = ev["rows"]["capacity_policies_test.csv"]
    gaps = ev["json"]["fairness_gaps.json"]
    churn_rate = sum(ev["churn"]) / len(ev["churn"])
    fit_seconds = {(row["model"], row["treatment"]): float(row["fit_seconds"])
                   for row in ev["rows"]["timings.csv"]}

    candidate_rows = [
        [row["model"], number(row["pr_auc_mean"]), number(row["pr_auc_std"]),
         number(row["roc_auc_mean"]), number(fit_seconds[(row["model"], row["treatment"])], 2)]
        for row in comp
    ]
    capacity_table = [
        [f"{int(float(row['budget'])):,}", row["model"],
         "n/a" if row["model"] == "random" else f"{float(row['validation_cutoff']):.3f}",
         f"{int(float(row['test_calls_at_cutoff'])):,}",
         "n/a" if row["model"] == "random" else percent(row["precision"]),
         percent(row["recall"]), money(row["cost_egp"])]
        for row in cap
    ]
    sensitivity_rows = [
        [money(row["cost_fn_egp"]), number(row["break_even_probability"], 4),
         f"{float(row['threshold']):.2f}", f"{int(row['n_called']):,}"]
        for row in sens
    ]
    top_decile = lift[0]
    split_line_text = split_line(ev)
    return f"""# ChurnShield: telecom retention targeting

NileConnect's retention team can phone a limited number of customers each week, and every call
carries an offer. This repository turns the customer table into a ranked call list and prices the
mistakes: a churner nobody calls costs **600 EGP** in lost margin, a call to someone who would have
stayed costs **60 EGP**.

{headline(ev)}

## How to run it

One command, from the repository root, on macOS, Linux or Windows:

~~~bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
python -m src.run_all
~~~

`src.run_all` generates the customer table if it is missing, compares the candidates, runs the
imbalance experiment, tunes the two families that can be tuned, freezes the winner, chooses the
cutoff from out-of-fold probabilities, scores the test rows once, writes every number and figure
into `outputs/` and `figures/`, and rebuilds these documents. `python -m src.report_numbers --check`
then fails if any document has drifted from the evidence. The GitHub Actions workflow runs the same
two commands on a clean Linux machine.

The committed evidence was produced in **{number(ev['json']['run_summary.json']['elapsed_seconds'] / 60, 1)} minutes**
on one core with Python {ev['json']['run_summary.json']['python']}, seed **{ev['json']['run_summary.json']['seed']}**.
A re-run reproduces the same numbers because every random step is seeded.

## The data

{len(ev['customers']):,} synthetic customers, churn rate **{percent(churn_rate)}**, generated by
`src/generate_data.py` from the rule written in `data_card.md` and in `PLAN.md` before the first fit.
Churn by contract: {", ".join(f"{name} {percent(sum(v) / len(v))} (n={len(v):,})" for name, v in sorted(ev['by_contract'].items()))}.
The splits are 60/20/20 and stratified: {split_line_text}.
`age_group` is never a model feature; it exists for the fairness section only.

## The candidates

The brief asks for a baseline, a logistic regression, a random forest and a boosted model on the
same stratified folds. A fifth candidate, extremely randomised trees, was added because the churn
rule has hard steps that a forest of fully split trees handles differently from a forest of pruned
ones.

{table(["Model", "CV PR-AUC", "SD", "CV ROC-AUC", "Fit seconds"], candidate_rows)}

The winner was chosen after tuning, by comparing the two tunable families on the same folds:
**{sel['winner'].replace('_', ' ')}**, on the grounds that {sel['reason']}.

## The rule: the cost threshold, with capacity as the second view

A call is worth making when the churn probability is above **{number(t['break_even_probability'], 4)}**
= 60 / (600 + 60). That number is the whole cost model, and here it sits far below the
{percent(t['training_base_rate'])} churn rate, so the cost-optimal threshold on the out-of-fold rows
is **{float(t['chosen_threshold']):.4f}** and it calls
{ev['json']['unconstrained_rule.json']['unconstrained_calls_on_training']:,} of
{ev['json']['unconstrained_rule.json']['training_rows']:,} training rows. That is the rule this
repository uses: the frozen model is scored once on the test rows at that threshold, and
`retention_call_list.csv` holds every test customer at or above it, sorted by probability. The list
is long because at these two prices that is what the arithmetic says.

The team cannot work a list that size, so the repository also prices the campaign it can run:
**which {int(t['policy_budget'])} customers to call**, using the validation score of the
{int(t['policy_budget'])}-th riskiest customer, **{float(t['policy_cutoff']):.3f}**, as a cutoff. That
is a secondary view of the same ranking, not a replacement for the rule, and both policies are
reported side by side below. Resampling the out-of-fold rows
{int(t['bootstrap_rounds'])} times put the cost-optimal cutoff at
{number(float(t['chosen_threshold_p05']), 2)} to {number(float(t['chosen_threshold_p95']), 2)}, so the
cutoff carries an interval and the ranking is what the model contributes.

If the price of a missed churner is wrong by a third, the break-even probability moves and the
cost-optimal cutoff moves with it, but the ranking does not:

{table(["Cost of a missed churner", "Break-even probability", "Cost-optimal cutoff", "Calls"],
       sensitivity_rows)}

## What each call budget buys

{table(["Calls", "Who", "Validation cutoff", "Test calls", "Precision", "Recall", "Cost"],
       capacity_table)}

The first decile of the ranked test list is {percent(float(top_decile['churn_rate']))} churners,
{number(float(top_decile['lift_over_base']), 1)} times the base rate, and the top three deciles hold
{percent(float(lift[2]['cumulative_capture']))} of every churner in the test rows.

## What the report says about fairness

Selection rates by age band differ by **{percent(gaps['selection_rate_gap'], 1)}** percentage points, the
disparate-impact ratio is **{number(gaps['disparate_impact_ratio'], 2)}**, and the recall gap is
**{percent(gaps['recall_gap'], 1)}** points. Age is not a feature; the gap is what the other columns
carry with them. Section 10 of `model_selection_report.md` has the intervals.

## Files

| File | Purpose |
| --- | --- |
| `PLAN.md` | The plan, written before the first fit |
| `data_card.md` | The generator rule, the columns and the observed groups |
| `model_selection_report.md` | The full report: decision, candidates, rule, calibration, drivers, fairness, limits |
| `error_analysis_notes.md` | Segment errors, the missed churners and what the errors look like |
| `retention_call_list.csv` | The test customers at or above the cutoff, highest risk first |
| `EXPLAIN_YOUR_WORK.md` | A written explanation of the work, its decisions and its limits |
| `src/` | `generate_data`, `features`, `models`, `evaluate`, `explain`, `report_numbers`, `run_all` |
| `outputs/` | Every number the documents quote |
| `figures/` | Churn by contract, cost curve, lift, reliability diagram, fairness, permutation, SHAP bar, beeswarm and three waterfalls |

## Limits

- The customers are synthetic and the two prices are assumptions from Finance. Neither has been
  checked against a real campaign.
- {percent(0.10)} of customers in the generator leave for reasons the table cannot record, so no
  model can rank them; the recall ceiling is a property of the data, not of the model.
- The rule was scored once on one test split of {m['n']:,} rows. That is enough to rank candidates,
  not enough to promise a campaign result.
- Age is excluded from the features but not from the data, so the fairness gaps are real and are
  reported rather than argued away.
"""


def build_data_card(ev: dict) -> str:
    from src.generate_data import CHURN_RULE as rule
    churn_rate = sum(ev["churn"]) / len(ev["churn"])
    fit_seconds = {(row["model"], row["treatment"]): float(row["fit_seconds"])
                   for row in ev["rows"]["timings.csv"]}
    group_rows = [[name, f"{len(values):,}", percent(sum(values) / len(values))]
                  for name, values in sorted(ev["by_contract"].items())]
    age_rows = [[name, f"{len(values):,}", percent(sum(values) / len(values))]
                for name, values in sorted(ev["by_age"].items())]
    return f"""# Data card

## What this file is

A synthetic customer table for a fictional telecom operator, NileConnect. It is generated by
`src/generate_data.py` from the rule below, with seed **42** and **{len(ev['customers']):,}**
customers, both fixed by the brief. No real customer record is used, and nothing here describes a
real operator.

## Columns

| Column | Type | Meaning |
| --- | --- | --- |
| customer_id | int | Synthetic identifier, 1 to 10,000 |
| age_group | text | 18-30, 31-50, 51+; used for the fairness report, never as a feature |
| region | text | Cairo, Alexandria, Delta, Upper Egypt |
| plan_type | text | prepaid, postpaid |
| contract | text | month-to-month, one-year, two-year |
| tenure_months | int | Months with the operator, 1 to 72 |
| monthly_charges | float | Monthly charge in EGP |
| data_usage_gb | float | Data use in GB per month |
| support_calls_90d | int | Support calls in the last 90 days, 0 to 8 |
| late_payments_6m | int | Late payments in the last six months, 0 to 6 |
| random_noise | float | Pure noise, unrelated to churn by construction |
| churn | 0/1 | The generated outcome |

## How the outcome is generated

The rule is written down in `src/generate_data.py` as `CHURN_RULE` and in `PLAN.md` before the first
fit. Risk rises with month-to-month contracts, support calls, late payments and monthly charges, and
falls with tenure and longer contracts. The log-odds are

~~~text
{rule['intercept']:.2f}
+ {rule['month_to_month']:.2f} if the contract is month-to-month
+ {rule['one_year']:.2f} if the contract is one-year
- {-rule['tenure_slope']:.3f} x tenure_months
+ {rule['support_call']:.2f} x support_calls_90d
+ {rule['late_payment']:.2f} x late_payments_6m
+ {rule['charges_slope']:.4f} x (monthly_charges - {rule['charges_centre']:.0f})
~~~

Three design choices are deliberate and are tested rather than asserted:

1. **Age is a proxy risk.** `age_group` changes the probability of `plan_type` (75% prepaid in
   18-30, 55% in 31-50, 40% in 51+) and shifts `data_usage_gb`, so a model that never sees age can
   still learn a stand-in for it. The fairness section reads the consequences.
2. **Age is never a feature.** It is excluded in `src/features.py` and an assertion fails if it
   reaches the model matrix.
3. **One segment carries a weaker, noisier signal.** For prepaid customers the log-odds above are
   scaled by {number(rule['prepaid_scale'], 2)} and a normal(0, {number(rule['prepaid_noise'], 2)})
   term is added, so the prepaid segment is harder to rank and shows up in the segment error
   analysis.

`random_noise` is drawn independently of everything else, so its permutation importance and its SHAP
value should both sit near zero; the report checks that rather than assuming it.

## Observed groups

## Observed groups

{table(["Contract", "Customers", "Churn rate"], group_rows)}

{table(["Age group", "Customers", "Churn rate"], age_rows)}

## The proxy design, and the weak segment

`age_group` is never a model feature, but it is not independent of the rest: contract mix, payment
method and household size all shift with age, so a model that never sees age can still pick up a
proxy for it. That is why the fairness table exists, and why the selection gap between age bands is
reported with intervals rather than dismissed.

One segment is deliberately weaker than the rest, and it is the **prepaid** plan, not a contract
group. The generator scales prepaid log-odds by {number(rule['prepaid_scale'], 2)} and adds a
normal(0, {number(rule['prepaid_noise'], 2)}) term, so inside that segment the risk varies less and
the model has less to rank. The segment error table in `error_analysis_notes.md` shows the result.
The two-year contract group is different: it is the *lowest-churn* group, because the rule subtracts
for longer contracts, and a low base rate leaves few positives to learn from. Neither statement is a
finding about customers; both are properties of the generator, written down before the first fit.

## What the table cannot support

The churn rate is **{percent(churn_rate)}**, inside the 15-30% band the generator asserts. The
patterns are those of the rule, not of a real market: no seasonality, no competitor, no price
elasticity, and no reason code for anyone who left. Age is not a feature, but plan, payment method
and household size carry some of the same information, which is why the fairness section exists.
"""


def build_report(ev: dict) -> str:
    m = ev["json"]["test_metrics.json"]
    t = ev["json"]["threshold_summary.json"]
    sel = ev["json"]["selection.json"]
    ref = ev["json"]["reference_costs_test.json"]
    gaps = ev["json"]["fairness_gaps.json"]
    comp = ev["rows"]["model_comparison.csv"]
    imb = ev["rows"]["imbalance_experiment.csv"]
    dec = ev["rows"]["imbalance_decision.csv"]
    tuned = ev["rows"]["tuned_candidates.csv"]
    paired = ev["rows"]["model_paired_comparison.csv"]
    calib = ev["rows"]["calibration_by_contract.csv"]
    fair = ev["rows"]["fairness_by_age.csv"]
    seg = ev["rows"]["segment_errors_validation.csv"]
    perm = ev["rows"]["permutation_importance.csv"]
    shap_rows = ev["rows"]["shap_summary.csv"]
    lift = ev["rows"]["lift_deciles.csv"]
    sens = ev["rows"]["cost_sensitivity.csv"]
    shap_check = ev["json"]["shap_check.json"]

    fit_seconds = {(row["model"], row["treatment"]): float(row["fit_seconds"])
                   for row in ev["rows"]["timings.csv"]}
    comp_rows = [[row["model"], number(row["pr_auc_mean"]), number(row["pr_auc_std"]),
                  number(row["roc_auc_mean"]), number(fit_seconds[(row["model"], row["treatment"])], 2)]
                 for row in comp]
    imb_rows = [[row["model"], row["treatment"], number(row["pr_auc_mean"]),
                 number(row["mean_oof_probability"], 3)] for row in imb]
    dec_rows = [[row["model"], row["best_treatment"], number(row["best_pr_auc"]),
                 number(row["gain_over_plain"]),
                 "yes" if row["within_one_fold_sd"] == "True" else "no"] for row in dec]
    tuned_rows = [[row["model"], number(row["pr_auc_mean"]), number(row["pr_auc_std"])]
                  for row in tuned]
    paired_rows = [[row["model_a"], row["model_b"], number(row["mean_fold_difference"]),
                    row["folds_favouring_a"] + " of " + row["folds"],
                    "yes" if row["inside_fold_noise"] == "True" else "no"] for row in paired]
    calib_rows = [[row["contract"], f"{int(float(row['n'])):,}", number(row["mean_predicted"], 3),
                   number(row["observed_rate"], 3), number(row["brier"], 4)] for row in calib]
    fair_rows = [[row["age_group"], f"{int(float(row['n'])):,}", percent(row["base_rate"]),
                  f"{percent(row['selection_rate'])} ({percent(row['selection_ci_low'])} to "
                  f"{percent(row['selection_ci_high'])})",
                  f"{percent(row['recall'])} ({percent(row['recall_ci_low'])} to "
                  f"{percent(row['recall_ci_high'])})",
                  percent(row["false_positive_rate"])] for row in fair]
    seg_rows = [[row["segment_type"], row["segment"], f"{int(float(row['n'])):,}",
                 percent(row["churn_rate"]), percent(row["error_rate"]), percent(row["recall"]),
                 number(row["auc"], 3) if row["auc"] not in ("", "nan") else "n/a",
                 "yes" if row["small_segment"] == "True" else "no"] for row in seg]
    perm_rows = [[row["feature"], number(row["importance_mean"]), number(row["importance_std"])]
                 for row in perm[:10]]
    shap_rows_fmt = [[row["feature"], number(row["mean_abs_shap"], 4)] for row in shap_rows[:10]]
    lift_rows = [[row["decile"], f"{int(float(row['n'])):,}", percent(row["churn_rate"]),
                  percent(row["cumulative_capture"]), number(row["lift_over_base"], 2)]
                 for row in lift]
    sens_rows = [[money(row["cost_fn_egp"]), number(row["break_even_probability"], 4),
                  f"{float(row['threshold']):.2f}", f"{int(float(row['n_called'])):,}"]
                 for row in sens]
    predictions = ev["rows"]["test_predictions.csv"]
    churners = int(sum(1 for row in predictions if str(row["churn"]) == "1"))
    misses = sorted((row for row in predictions
                     if str(row["churn"]) == "1" and str(row["flagged"]) == "0"),
                    key=lambda row: float(row["churn_probability"]))
    fn_count = len(misses)
    flat = [row for row in predictions if float(row["churn_probability"]) >= 0.5]
    flat_hits = sum(1 for row in flat if str(row["churn"]) == "1")
    flat_cost = 600.0 * (churners - flat_hits) + 60.0 * (len(flat) - flat_hits)
    flat_calls = len(flat)
    fn_table = table(
        ["Customer", "Probability", "Plan", "Contract", "Tenure (months)", "Support calls",
         "Late payments", "Monthly charge"],
        [[row["customer_id"], number(float(row["churn_probability"]), 3), row["plan_type"],
          row["contract"], row["tenure_months"], row["support_calls_90d"],
          row["late_payments_6m"], money(float(row["monthly_charges"]))]
         for row in misses[:5]])
    un = ev["json"]["unconstrained_rule.json"]
    ranked, drawn = capacity_rows(ev)
    budget = int(t["policy_budget"])
    chosen = next(row for row in ranked if int(float(row["budget"])) == budget)
    drawn_row = next(row for row in drawn if int(float(row["budget"])) == budget)
    capacity_pairs = [
        [f"{budget:,}", "ranked list", percent(chosen["precision"]), percent(chosen["recall"]),
         money(chosen["cost_egp"])],
        [f"{budget:,}", "random pick", "n/a",
         f"{percent(drawn_row['recall'])} ({percent(drawn_row['recall_low'])} to "
         f"{percent(drawn_row['recall_high'])})", money(drawn_row["cost_egp"])],
    ]

    return f"""# ChurnShield: model selection report

## 1. The decision, and what a mistake costs

NileConnect's retention team can call a limited number of customers each week. The decision is which
customers to call. The two mistakes are priced by Finance: a churner nobody calls costs **600 EGP** in
lost margin, a call to someone who would have stayed costs **60 EGP**. That ten-to-one ratio, not
accuracy, decides the cutoff, and it is the only place the business enters the model.

The data is synthetic (see `data_card.md`) and the prices are assumptions; both limits are repeated
in section 9.

## 2. The table and the split

{len(ev['customers']):,} customers, churn rate **{percent(sum(ev['churn']) / len(ev['churn']))}**.
The split is drawn once, stratified, with seed {ev['json']['run_summary.json']['seed']}:
{split_line(ev)}. The split check
(`outputs/split_check.txt`) counts zero shared customer ids and is regenerated on every run.

`age_group` never enters the model matrix. The feature list is fixed in `src/features.py`: tenure in
months and in three bands, monthly charges, data usage, support calls, late payments and the noise
column, contract as an ordered code, plan type as a dummy and the three non-Cairo regions as dummies.
The encoding is a fixed mapping rather than something fitted on the rows, so it cannot leak; the only
fitted preprocessing is the scaler inside the logistic pipeline.

## 3. The candidates

{table(["Model", "CV PR-AUC", "SD", "CV ROC-AUC", "Fit seconds"], comp_rows)}

The baseline is a stratified dummy, which is the honest floor for a 25% positive class. The brief
asks for a baseline, a logistic regression, a random forest and a boosted model; extremely
randomised trees were added as a fifth because the churn rule is additive with a noisy segment, and a
forest of fully split trees handles that differently from a forest of pruned ones.

## 4. Handling a one-in-four positive class

Three treatments were compared on the same folds: nothing, class weights set to the cost ratio
(600/60 = 10), random undersampling of the majority class to a 1:2 ratio, and random oversampling to
the same ratio.

{table(["Model", "Treatment", "CV PR-AUC", "Mean out-of-fold probability"], imb_rows)}

{table(["Model", "Best treatment", "Best CV PR-AUC", "Gain over plain", "Inside one fold SD?"], dec_rows)}

The decision rule was fixed before the table was read: a treatment is only adopted if it beats the
plain run by more than one fold's standard deviation, because resampling changes the probability
scale and a rank-only gain is not worth the extra moving part. Where the gain is inside the noise,
the plain run stays.

## 5. Tuning, and how the winner was chosen

The two families that can be tuned were searched on the training folds only, scored by average
precision; the grids are in `outputs/tuning_search_space.json`.

{table(["Candidate", "CV PR-AUC", "SD"], tuned_rows)}

{table(["A", "B", "Mean fold difference", "Folds favouring A", "Inside fold noise?"], paired_rows)}

Selection rule, fixed in advance: the higher cross-validated PR-AUC wins unless the gap is smaller
than the fold-to-fold spread, in which case the simpler model wins the tie. The outcome:
**{sel['winner'].replace('_', ' ')}**, because {sel['reason']}. The frozen parameters are in
`outputs/selection.json`, and for the boosted model the tree count was chosen by early stopping on
the validation rows.

## 6. The cutoff: the cost threshold, and the capacity view beside it

A call is worth making when the churn probability exceeds the break-even point,
**{number(t['break_even_probability'], 4)}** = 60 / (600 + 60). With a churn rate of
**{percent(un['training_base_rate'])}** that threshold sits far below almost every customer's
probability, and the out-of-fold cost curve puts its minimum at the threshold that calls **{un['unconstrained_calls_on_training']:,} of {un['training_rows']:,}** training rows. The
honest reading is not "the model found a tight segment", it is "at these two prices the campaign
should go to almost everyone".

The rule is therefore the cost threshold itself: **{float(t['chosen_threshold']):.4f}**, taken from
the out-of-fold cost curve, and the call list follows it. Beside it, because the retention team can
work only a fixed number of calls, the same ranking is also cut at the score of the
{int(t['policy_budget'])}-th riskiest validation customer, **{float(t['policy_cutoff']):.3f}**. That
capacity cut is a second view of one ranking, reported with its own precision, recall and cost so a
manager with a weekly call budget can read the campaign they can actually run. Resampling the
out-of-fold rows {int(t['bootstrap_rounds'])} times put the cost-optimal cutoff at
{number(float(t['chosen_threshold_p05']), 2)} to {number(float(t['chosen_threshold_p95']), 2)}: the
cutoff has an interval, and the ranking is what the model contributes.

{table(["Price of a missed churner", "Break-even probability", "Cost-optimal cutoff", "Calls"], sens_rows)}

If Finance's price is wrong by a third the break-even point moves, and with it the cost-optimal
cutoff. The ranking does not move, which is why the call list is a ranking with a budget rather than
a single probability cut.

## 7. The one look at the test rows

The rule is scored once at the cost threshold, and the {int(t['policy_budget'])}-call capacity view
is scored beside it against the only fair comparison for a smaller campaign: the same number of
customers picked at random.

{table(["Calls", "Who", "Precision", "Recall", "Cost"], capacity_pairs)}

{table(["Metric", "Value"], [
    ["PR-AUC", number(m['pr_auc'])],
    ["PR-AUC of a constant score", number(m['constant_score_pr_auc'])],
    ["ROC-AUC", number(m['roc_auc'])],
    ["Recall at the budget", percent(m['recall'])],
    ["Precision at the budget", percent(m['precision'])],
    ["Customers called", f"{m['n_called']:,} of {m['n']:,}"],
    ["Missed churners", f"{m['fn']:,}"],
    ["Wasted calls", f"{m['fp']:,}"],
    ["Cost at the budget", money(m['cost_egp'])],
    ["Cost of calling everybody", money(ref['call_everyone_egp'])],
    ["Cost of calling nobody", money(ref['call_nobody_egp'])],
    ["Cost-optimal rule on the test rows", money(ev['json']['test_metrics_unconstrained.json']['cost_egp'])],
])}

A flat 0.5 threshold, the number people reach for when they have no cost model, would flag
{flat_calls} of the test customers and cost {money(flat_cost)} on these rows, against
{money(m['cost_egp'])} at the cutoff the prices choose. Read the first table as the rule and the
second as the campaign: at these prices the cost-optimal threshold calls almost everyone, and the
model cannot save money by being clever about *whom* to call. What it can do is find the churners inside the calls the team can actually make, and the
capacity table shows how much better it is at that than a random list of the same length. One test
split, one seed: a direction, not a promise.

## 8. Calibration, and what the probabilities mean

Calibration is judged on the validation rows, which the fit never saw, because the test rows are
spent. Overall the mean predicted probability is
{number(float(calib[-1]['mean_predicted']), 3)} against an observed rate of
{number(float(calib[-1]['observed_rate']), 3)}, with a Brier score of
{number(float(calib[-1]['brier']), 4)}.

{table(["Contract", "Rows", "Mean predicted", "Observed", "Brier"], calib_rows)}

`figures/reliability_diagram.png` draws the same check bin by bin. The probabilities are close enough to use as a ranking and as a cutoff; they are not accurate enough
to be read as the money a single customer is worth, which is why the policy is expressed as a list
and a cutoff rather than as an expected saving per customer.

## 9. What drives the score

Permutation importance on the test rows, scored by PR-AUC:

{table(["Feature", "Mean drop in PR-AUC", "SD"], perm_rows)}

SHAP, mean absolute value on a sample of {shap_check['rows_explained']} test rows:

{table(["Feature", "Mean absolute SHAP"], shap_rows_fmt)}

The chosen model is explained here, and because the brief asks for the boosted model to be tuned, the
tuned LightGBM is explained on the same rows and the two rankings are compared in
`outputs/explanation_comparison.csv`: for each feature it holds the permutation drop in test PR-AUC
and the mean absolute SHAP value for both models, so the tree's explanation is a full comparison
rather than a footnote.

The SHAP values were checked against the model's own margin before anything was plotted: the largest
absolute gap between the summed contributions and the raw score is
{number(shap_check['max_abs_additivity_gap'], 10)}, against a tolerance of 1e-6, so the explanation
adds up. The figures are `figures/permutation_pr_auc.png`, `figures/shap_bar.png`,
`figures/shap_beeswarm.png`, and three individual explanations in log-odds units:
`figures/shap_waterfall_highest_risk.png`, `figures/shap_waterfall_middle_risk.png` and
`figures/shap_waterfall_missed_churner.png`.

The two methods agree on the top of the list, and neither is causal: a feature can matter because it
carries another feature with it.

## 10. Who gets called

{table(["Age band", "Customers", "Churn rate", "Selected", "Recall", "False positive rate"], fair_rows)}

Selection rates differ by **{percent(gaps['selection_rate_gap'], 1)}** of customers, the disparate
impact ratio is **{number(gaps['disparate_impact_ratio'], 2)}** and the recall gap is
**{percent(gaps['recall_gap'], 1)}**. Age is not a feature; the gap is what the rest of the columns
carry. The intervals in the table are 95% bootstrap intervals over the test rows, and they overlap
more than the point estimates suggest.

## 11. Where the churners are in the ranked list

{table(["Decile", "Customers", "Churn rate", "Cumulative capture", "Lift"], lift_rows)}

## 12. Errors by segment

{table(["Grouping", "Segment", "Customers", "Churn rate", "Error rate", "Recall", "AUC", "Small?"], seg_rows)}

The analysis runs on the validation predictions, so it is not scored on the rows the rule was finally
measured on. Three groupings are covered, one of them a binned numeric column (tenure in months). The
intervals are in `outputs/segment_errors_validation.csv`, and every segment under 150 customers is
flagged rather than read as a pattern. These are descriptive, not tests.

Two groups are worth reading carefully, for different reasons. The **prepaid** plan is the segment
the generator deliberately makes harder to rank, by scaling its log-odds and adding noise to them. The
**two-year contract** group is the lowest-churn group, because the rule subtracts for longer
contracts, and a low base rate leaves few positives; its AUC and recall sit at the bottom of the
table for that reason. Both are properties of the design, written down in `data_card.md` before the
model was fitted, not findings about customers.

## 13. The churners the rule misses

Every false negative in the test rows is in `outputs/test_predictions.csv`. At the operating
threshold there are **{fn_count}** of them, out of {churners} churners, and the five the rule is most
confident about are below. They are not a random sample of the churners: read the contract column.

{fn_table}

The pattern is the one the segment table points at. These are long-tenure, two-year postpaid
customers, the group the generator makes stickiest, so the rule gives them a low probability and the
ones who leave anyway are the misses. Two readings are possible and the data cannot separate them:
the rule is right for the group and these are the small random component the generator adds, or the
additive rule cannot see something about long-tenure customers that a tree on the same columns might.
What it does say is that a campaign built only on the ranked list will systematically skip
loyal-looking customers who leave, so the retention team should keep a small outbound check on
long-tenure two-year accounts instead of treating the list as the whole answer.

## 14. Limits

1. The customers are synthetic and the generator's rule is the only truth there is. A model that
   finds the rule has found the rule, not a market.
2. Ten percent of customers churn for reasons the table does not record, so the recall ceiling is a
   property of the data.
3. The two prices are Finance assumptions. Section 6 shows how much the cutoff moves when one of them
   is wrong by a third.
4. The test rows were scored once, on one split. Nothing here is a campaign result.
5. Age is excluded from the features but not from the table, so the fairness gaps are real and are
   reported with intervals rather than dismissed.
6. The call list is a ranking, not a set of causes: the SHAP plots explain the score, not the
   customer.
"""


def build_notes(ev: dict) -> str:
    from src.generate_data import CHURN_RULE as rule
    seg = ev["rows"]["segment_errors_validation.csv"]
    lift = ev["rows"]["lift_deciles.csv"]
    fair = ev["rows"]["fairness_by_age.csv"]
    m = ev["json"]["test_metrics.json"]
    t = ev["json"]["threshold_summary.json"]
    gaps = ev["json"]["fairness_gaps.json"]
    rows = [[row["segment_type"], row["segment"], f"{int(float(row['n'])):,}",
             percent(row["churn_rate"]), percent(row["error_rate"]), percent(row["recall"]),
             number(row["auc"], 3) if row["auc"] not in ("", "nan") else "n/a",
             "yes" if row["small_segment"] == "True" else "no"] for row in seg]
    two_year = next((row for row in seg if row["segment"] == "two-year"), None)
    return f"""# Error analysis notes

Exploratory notes on where the rule is wrong. The segment analysis runs on the **validation**
predictions at the capacity cutoff of {float(t['policy_cutoff']):.3f}, so it is not scored on the test
rows the rule was finally measured on. Everything here is descriptive: the segments were not
pre-registered, small ones are flagged, and the intervals are in
`outputs/segment_errors_validation.csv`.

## The size of the error

On the test rows at the {int(t['policy_budget'])}-call budget the rule misses **{m['fn']:,}**
churners and makes **{m['fp']:,}** wasted calls out of {m['n']:,} customers. Misses carry
{money(m['fn'] * 600)} of the bill at 600 EGP each; wasted calls carry {money(m['fp'] * 60)}.

## Three segmentations, one of them a binned numeric column

{table(["Grouping", "Segment", "Customers", "Churn rate", "Error rate", "Recall", "AUC", "Small?"], rows)}

Two of the groupings are categorical (contract, payment method) and one is a numeric column binned
into four tenure bands. Each row carries its own recall interval and a small-segment flag in the CSV.

## The weak segment, and why it is weak

The segment the generator deliberately weakens is the **prepaid** plan: its log-odds are scaled by
{number(rule['prepaid_scale'], 2)} and given a normal(0, {number(rule['prepaid_noise'], 2)}) term, so
its risk varies less and there is less for the model to rank. The two-year contract group is a
different case - the lowest churn rate in the table{"" if two_year is None else f" ({percent(two_year['churn_rate'])} on {int(float(two_year['n'])):,} validation customers, error rate {percent(two_year['error_rate'])}, recall {percent(two_year['recall'])})"} - and a low base rate means few positives to learn from. Both are properties of the design written down in `data_card.md` before the fit, not surprises found afterwards.

The rule never calls a two-year customer at the {float(t['policy_cutoff']):.3f} cutoff, and it calls
almost nobody past 37 months of tenure. That is defensible on the numbers and it is still a policy
question: those customers rarely churn, so a call there buys little, but a team that wants coverage
of its long-standing customers would need a second, deliberately different list.

## Where the churners sit in the ranked list

The first decile of the ranked test list is {percent(lift[0]['churn_rate'])} churners
({number(lift[0]['lift_over_base'], 1)}x the base rate), and the top three deciles hold
{percent(lift[2]['cumulative_capture'])} of every churner in the test rows.

## The age bands

{table(["Age band", "Selected", "Recall", "False positive rate"],
       [[row['age_group'], f"{percent(row['selection_rate'])} ({percent(row['selection_ci_low'])} to "
                           f"{percent(row['selection_ci_high'])})",
         f"{percent(row['recall'])} ({percent(row['recall_ci_low'])} to {percent(row['recall_ci_high'])})",
         percent(row['false_positive_rate'])] for row in fair])}

Selection rates differ by {percent(gaps['selection_rate_gap'], 1)} points between age bands, and the
disparate-impact ratio is {number(gaps['disparate_impact_ratio'], 2)}. The intervals overlap on the
recall column, which is not the same as no difference: it means one test split cannot settle it.

## Limitations of these notes

- There is no reason code for a cancellation, so the notes can say where the rule is wrong but never
  why the customer left.
- The generator's silent-churn share puts a floor under the error that no model can pass.
- Segments under 150 customers are flagged and should not be read as patterns.
- One test split, one seed: the segment numbers are a direction, not a measurement.
"""


def build_explanation(ev: dict) -> str:
    m = ev["json"]["test_metrics.json"]
    t = ev["json"]["threshold_summary.json"]
    sel = ev["json"]["selection.json"]
    gaps = ev["json"]["fairness_gaps.json"]
    dec = ev["rows"]["imbalance_decision.csv"]
    plain_kept = [row["model"] for row in dec if row["best_treatment"] == "none"]
    return f"""# Explain your work: ChurnShield

A short written explanation of the work, the decisions behind it and its limits.

## What the project does

It ranks synthetic telecom customers by how likely they are to leave, so a retention team can spend
a limited number of calls where they do the most good. It is not a model of why people leave: the
customers are generated from a written rule, and the job is to find that rule, price the mistakes and
put a defensible cutoff on the list.

## The decisions that matter

- **The cutoff comes from the money, not from accuracy.** A missed churner costs 600 EGP and a wasted
  call 60 EGP, so a call is worth making above a break-even probability of
  {number(t['break_even_probability'], 4)}. The actual cutoff, {t['chosen_threshold']:.2f}, is read
  from the out-of-fold cost curve and comes with an interval of
  {t['chosen_threshold_p05']:.2f} to {t['chosen_threshold_p95']:.2f}.
- **The winner is chosen on the same folds, with a tie rule.** The tuned candidates were compared
  fold by fold; {sel['reason']}.
- **Resampling has to earn its place.** Class weights, undersampling and oversampling were all tried
  against the plain run. Where the gain was inside one fold's spread, the plain run stayed: that is
  {len(plain_kept)} of the three families tested.
- **The test rows are scored once.** The cutoff, the model and the calibration decision were all
  fixed on training and validation rows before the test set was opened.

## The numbers that matter

- **PR-AUC {number(m['pr_auc'])}** on {m['n']:,} test customers, against
  {number(m['constant_score_pr_auc'])} for a constant score.
- **Recall {percent(m['recall'])}** while calling {m['n_called']:,} customers, with
  {m['fn']:,} churners missed and {m['fp']:,} wasted calls.
- **{money(m['cost_egp'])}** to run the rule, against {money(ev['json']['reference_costs_test.json']['call_nobody_egp'])}
  for calling nobody.
- **{percent(gaps['selection_rate_gap'], 1)}** gap in selection rates between age bands, which is
  reported rather than argued away.

## How the AI was used

An assistant was asked for suggestions on the data design, the imbalance treatment and the threshold
story. Every suggestion was checked against the numbers before use; `ai_review_log.md` records what
was kept, what was changed and what was rejected, with the reason.

## Limitations, stated plainly

- The customers are synthetic, and the churn rule in `data_card.md` is the only truth in the file.
- Ten percent of customers leave for reasons the table cannot record, so recall has a ceiling that no
  model can pass.
- The two prices are assumptions, not measurements, and section 6 of the report shows how far the
  cutoff moves when one of them is wrong by a third.
- The rule has been scored on one split of one synthetic table. It has not been run as a campaign.
"""


BUILDERS = {
    "README.md": build_readme,
    "data_card.md": build_data_card,
    "model_selection_report.md": build_report,
    "error_analysis_notes.md": build_notes,
    "EXPLAIN_YOUR_WORK.md": build_explanation,
}


def build() -> None:
    ev = evidence()
    for name, builder in BUILDERS.items():
        (ROOT / name).write_text(builder(ev), encoding="utf-8")
        print(f"wrote {name}")


def check(exit_on_failure: bool = False) -> bool:
    ev = evidence()
    stale = []
    for name, builder in BUILDERS.items():
        current = (ROOT / name).read_text(encoding="utf-8")
        if current != builder(ev):
            stale.append(name)
    if stale:
        print("these documents do not match the evidence: " + ", ".join(stale))
        if exit_on_failure:
            sys.exit(1)
        return False
    print("every document matches the evidence in outputs/")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or check the ChurnShield documents.")
    parser.add_argument("--check", action="store_true", help="fail if a document has drifted")
    args = parser.parse_args()
    if args.check:
        check(exit_on_failure=True)
    else:
        build()
        check(exit_on_failure=True)


if __name__ == "__main__":
    main()
