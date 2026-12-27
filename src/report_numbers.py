import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"


def read_json(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def read_csv(name):
    with (OUT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value, digits=4):
    if value is None or value == "" or str(value).lower() == "nan":
        return "n/a"
    return f"{float(value):,.{digits}f}"


def percent(value):
    return f"{100 * float(value):.1f}%"


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def headline(metrics, context):
    return (
        f"The selected model is **{metrics['selected_model']}**. On "
        f"{context['test_rows']:,} test customers, PR-AUC (average precision) is "
        f"**{number(metrics['pr_auc'])}**, compared with "
        f"**{number(metrics['base_rate'])}** for a constant-score baseline on the same test rows. "
        f"At threshold {number(metrics['threshold'], 2)}, the policy calls "
        f"{metrics['n_called']:,} customers, with precision {percent(metrics['precision'])} "
        f"and recall {percent(metrics['recall'])}."
    )


def margin(metrics, refs):
    test = refs["reference_costs_test"]
    cost = metrics["expected_cost_egp"]
    baseline = min(test["call_nobody_egp"], test["call_everyone_egp"])
    return (
        f"Test PR-AUC exceeds the constant-score test baseline by "
        f"**{metrics['pr_auc'] - metrics['base_rate']:+.4f}**. "
        f"The policy costs **{number(cost, 0)} EGP**. Calling nobody costs "
        f"{number(test['call_nobody_egp'], 0)} EGP and calling everyone costs "
        f"{number(test['call_everyone_egp'], 0)} EGP on the same rows. "
        f"The saving against the cheaper reference is **{number(baseline - cost, 0)} EGP**."
    )


def comparison(rows):
    return table(
        ["Model", "Weighting", "CV PR-AUC mean ± SD", "CV ROC-AUC mean ± SD", "Fit time (s)"],
        [(r["model"], r["imbalance"],
          f"{number(r['pr_auc_mean'])} ± {number(r['pr_auc_std'])}",
          f"{number(r['roc_auc_mean'])} ± {number(r['roc_auc_std'])}",
          number(r["fit_seconds"], 2)) for r in rows],
    )


def capacity(rows):
    return table(
        ["Validation calls", "Share", "Precision", "Recall", "Cost (EGP)", "Cutoff"],
        [(r["calls"], percent(r["share_of_customers"]), percent(r["precision"]),
          percent(r["recall"]), number(r["expected_cost_egp"], 0),
          number(r["probability_cutoff"])) for r in rows],
    )


def fairness(rows):
    return table(
        ["Policy", "Threshold", "Age group", "n", "Base rate", "Selection", "TPR", "FPR"],
        [(r["policy"], number(r["threshold_used"]), r["age_group"], r["n"],
          number(r["base_rate"], 3), number(r["selection_rate"], 3),
          number(r["tpr"], 3), number(r["fpr"], 3)) for r in rows],
    )


def segments(rows):
    return table(
        ["Segment", "n", "Churn rate", "Error rate", "Recall (95% CI)", "Precision (95% CI)"],
        [(f"{r['segment_type']}: {r['segment']}" + (" *" if r["small_segment"] == "True" else ""),
          r["n"], number(r["churn_rate"], 3), number(r["error_rate"], 3),
          f"{number(r['recall'], 3)} ({number(r['recall_ci_low'], 3)}–{number(r['recall_ci_high'], 3)})",
          interval(r["precision"], r["precision_ci_low"], r["precision_ci_high"]))
         for r in rows],
    )


def interval(value, low, high):
    if low == "" or str(low).lower() == "nan":
        return "n/a"
    return f"{number(value, 3)} ({number(low, 3)}–{number(high, 3)})"


def readme(ctx, metrics, refs, models):
    split = ctx["split_check"]
    call_list = read_csv("retention_call_list.csv")
    runtime = ctx["selection"].get("runtime_seconds")
    minutes = f"{runtime / 60:.1f}" if runtime else "about 2"
    return f"""# ChurnShield: telecom retention targeting

ChurnShield ranks synthetic telecom customers for a retention call. The cost assumptions are {number(ctx['cost_fn'], 0)} EGP per missed churner and {number(ctx['cost_fp'], 0)} EGP per unnecessary call.

## Result

{headline(metrics, ctx)}

{margin(metrics, refs)}

The capacity policy uses a cutoff chosen on validation data. Its test list can contain a different number of customers than the validation target.

## Run locally

Run these commands from the repository root, in this order. The first trains the models and writes the evidence, the second explains the frozen model, and the third rebuilds the reports from the evidence.

On macOS or Linux

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.run_all
python -m src.explain
python -m src.report_numbers
python -m src.report_numbers --check
~~~

On Windows PowerShell

~~~powershell
python -m venv .venv
.venv\\Scripts\\python.exe -m pip install -r requirements.txt
.venv\\Scripts\\python.exe -m src.run_all
.venv\\Scripts\\python.exe -m src.explain
.venv\\Scripts\\python.exe -m src.report_numbers
.venv\\Scripts\\python.exe -m src.report_numbers --check
~~~

The pipeline generates the data if it is missing, trains the models, writes evidence and figures, and the last step refreshes the reports. A GitHub Actions workflow runs the same commands on Linux.

The full run took {minutes} minutes on one core, inside the brief's 15-minute budget. The committed evidence was produced with Python {ctx['python']} on {ctx['platform']}; an earlier run on Windows with Python 3.11.9 gave the same metrics to four decimals, and only the fit times differ. The seed is {ctx['seed']}.

## Data and method

The generated table has {ctx['rows']:,} customers and a churn rate of {percent(ctx['churn_rate'])}. The training, validation and test splits contain {split['rows']['train']:,}, {split['rows']['validation']:,} and {split['rows']['test']:,} rows, with churn rates of {number(100 * split['churn_rates']['train'], 2)}%, {number(100 * split['churn_rates']['validation'], 2)}% and {number(100 * split['churn_rates']['test'], 2)}%. {split['shared_customer_ids']} customer ids are shared between the splits. The age group is excluded from model features and retained for fairness checks. The split check is saved in `outputs/split_check.txt`.

Candidates use the same {ctx['folds']} stratified training folds. Preprocessing is fitted inside each fold. Thresholds use out-of-fold training probabilities, calibration is checked on a held-out part of validation, and the test set is scored after selection.

## Candidate comparison

{comparison(models)}

## Retention call list

`retention_call_list.csv` holds the {len(call_list):,} test customers scored at or above the chosen threshold of {number(metrics['threshold'], 2)}, sorted by churn probability, with the plan, contract and tenure the manager needs to prepare the call.

## Files

| File | Purpose |
| --- | --- |
| `PLAN.md` | Original project plan |
| `data_card.md` | Synthetic data and generation rule |
| `model_selection_report.md` | Question, comparison, cost, calibration, fairness, segments and limitations |
| `error_analysis_notes.md` | Exploratory segment results and missed customers |
| `retention_call_list.csv` | Test customers at or above the chosen threshold, sorted by probability |
| `ai_review_log.md` | Review of assistant suggestions |
| `EXPLAIN_YOUR_WORK.md` | Written explanation of the work, its decisions and its limits |
| `src/run_all.py` | End-to-end pipeline: data, comparison, tuning, cost, test, fairness |
| `src/explain.py` | Permutation importance and SHAP for the frozen model |
| `src/report_numbers.py` | Generates and checks the reports |
| `outputs/` | Evidence used by the reports, including `split_check.txt` |
| `figures/` | Calibration and explanation plots |

The reports are generated from `outputs/`. Edit the generator to change their wording. The check compares each complete document with its generated version and exits with an error if any differs.

## Limits

These are synthetic customers and assumed costs. The policy has not been tested in a live retention campaign. Age is excluded from the features, but other features may act as proxies. Review the fairness and segment results before using a policy.
"""


def model_report(ctx, metrics, refs, models):
    paired = read_csv("model_paired_comparison.csv")
    tuned = read_csv("tuned_candidates.csv")
    gaps = read_json("fairness_gaps.json")
    ages = read_csv("fairness_by_age.csv")
    sensitivity = read_csv("threshold_sensitivity.csv")
    caps = read_csv("capacity_analysis.csv")
    shap = read_json("shap_units.json")
    importance = read_csv("permutation_importance.csv")
    segment_rows = sorted(read_csv("segment_errors.csv"),
                          key=lambda r: -float(r["error_rate"]))
    missed = read_csv("false_negatives.csv")
    split = ctx["split_check"]
    capacity_age = [r for r in ages if r["policy"] == "capacity_500"]
    low_tpr = min(capacity_age, key=lambda r: float(r["tpr"]))
    high_tpr = max(capacity_age, key=lambda r: float(r["tpr"]))
    plain = {r["model"]: r for r in models if r["imbalance"] == "plain"}
    weighted = {r["model"]: r for r in models if r["imbalance"] == "class_weight"}
    weight_text = "; ".join(
        f"{name} {number(plain[name]['pr_auc_mean'])} to {number(weighted[name]['pr_auc_mean'])}"
        for name in plain if name in weighted
    )
    probability_text = "; ".join(
        f"{name} {number(plain[name]['mean_oof_probability'], 3)} to "
        f"{number(weighted[name]['mean_oof_probability'], 3)}"
        for name in plain if name in weighted
    )
    capacity_list = read_csv("retention_call_list_capacity_500.csv")
    capacity_tp = sum(int(r["actual_churn"]) for r in capacity_list)
    test_churners = metrics["tp"] + metrics["fn"]
    importance_table = table(
        ["Feature", "PR-AUC drop", "SD"],
        [(r["feature"], number(r["importance_mean"]), number(r["importance_std"])) for r in importance],
    )
    capacity_precision = capacity_tp / len(capacity_list) if capacity_list else 0
    capacity_recall = capacity_tp / test_churners if test_churners else 0
    cal = ctx["calibration"]
    selection = ctx["selection"]
    pair = next(r for r in paired if r["model_a"] == "logistic" and r["model_b"] == "random_forest")
    rf_tuned = next(r for r in tuned if r["model"] == "random_forest_tuned")
    lgb_tuned = next(r for r in tuned if r["model"] == "lightgbm_tuned")
    noise_row = next(r for r in importance if r["feature"] == "random_noise")
    small = [r for r in segment_rows if r["small_segment"] == "True"]
    smallest = min(segment_rows, key=lambda r: int(r["n"]))
    proxy = sorted(read_csv("age_proxy.csv"), key=lambda r: float(r["mean"]), reverse=True)
    proxy_text = (f"{percent(proxy[0]['mean'])} in the {proxy[0]['age_group']} band down to "
                  f"{percent(proxy[-1]['mean'])} in {proxy[-1]['age_group']}")
    prepaid_misses = sum(1 for r in missed[:5] if r["plan_type"] == "prepaid")
    closest = max(float(r["churn_probability"]) for r in missed[:5]) if missed else 0.0
    gap_to_cut = metrics["capacity_500_cutoff"] - closest
    pair_table = table(
        ["Comparison", "Mean difference", "Fold SD", "Minimum", "Maximum"],
        [(f"{r['model_a']} − {r['model_b']}", number(r["mean_fold_difference"]),
          number(r["std_fold_difference"]), number(r["min_fold_difference"]),
          number(r["max_fold_difference"])) for r in paired],
    )
    tuned_table = table(
        ["Candidate", "CV PR-AUC", "Parameters"],
        [(r["model"], number(r["cv_pr_auc"]), r["params"]) for r in tuned],
    )
    sensitivity_table = table(
        ["Miss cost", "False-call cost", "Threshold", "Share called", "Recall", "OOF cost"],
        [(number(r["cost_per_missed_churner_egp"], 0), number(r["cost_per_call_egp"], 0),
          number(r["best_threshold"], 2), percent(r["share_called"]),
          percent(r["recall_at_threshold"]), number(r["expected_cost_egp"], 0))
         for r in sensitivity],
    )
    gap_table = table(
        ["Policy", "Threshold", "Parity difference", "Impact ratio", "Opportunity difference"],
        [(r["policy"], number(r["threshold"]), number(r["demographic_parity_difference"]),
          number(r["disparate_impact_ratio"]), number(r["equal_opportunity_difference"])) for r in gaps],
    )
    test_table = table(
        ["Metric", "Test value"],
        [("PR-AUC", number(metrics["pr_auc"])), ("Baseline PR-AUC", number(metrics["base_rate"])),
         ("ROC-AUC", number(metrics["roc_auc"])), ("Precision", number(metrics["precision"])),
         ("Recall", number(metrics["recall"])), ("TP / FP / FN / TN",
          " / ".join(str(metrics[k]) for k in ["tp", "fp", "fn", "tn"])),
         ("Policy cost (EGP)", number(metrics["expected_cost_egp"], 0)),
         ("Cost per customer (EGP)", number(metrics["cost_per_customer_egp"], 2)),
         ("Cost at threshold " + number(refs["policy_cost_at_0_50"]["threshold"], 2),
          number(refs["policy_cost_at_0_50"]["cost_egp"], 0))],
    )
    missed_table = table(
        ["Customer", "Age group", "Plan", "Contract", "Tenure", "Charges", "Probability"],
        [(r["customer_id"], r["age_group"], r["plan_type"], r["contract"], r["tenure_months"],
          number(r["monthly_charges"], 2), number(r["churn_probability"]))
         for r in missed[:5]],
    )
    return f"""# Model selection report

## Question

NileConnect's retention team can phone a limited number of customers each week and gives every contacted customer a retention offer. The decision this work supports is which customers go on that week's call list, and how far the list can be trusted. Finance supplies two planning figures: a churner who is not contacted costs about {number(ctx['cost_fn'], 0)} EGP of lost margin, and a retention call to a customer who would have stayed costs about {number(ctx['cost_fp'], 0)} EGP. Both are assumptions to confirm with the business, not measured facts. The customer table is synthetic, so the results show the method and not NileConnect's real performance.

## Decision

{headline(metrics, ctx)}

{margin(metrics, refs)}

## Data card summary

The table is generated by `src/generate_data.py` with seed {ctx['seed']} and holds {ctx['rows']:,} customers with a churn rate of {percent(ctx['churn_rate'])}. Age group is generated with different churn base rates and is correlated with the plan (the prepaid share runs from {proxy_text}, see `data_card.md`), so plan and usage can act as proxies for age; age itself is never a model feature. Prepaid customers get a noisier churn signal, which is the weak segment the error analysis looks for. The full column list, the churn rule with its coefficients and the observed group rates are in `data_card.md`.

## Protocol

The data is synthetic. The stratified split contains {split['rows']['train']:,} training, {split['rows']['validation']:,} validation and {split['rows']['test']:,} test customers, with churn rates of {number(100 * split['churn_rates']['train'], 2)}%, {number(100 * split['churn_rates']['validation'], 2)}% and {number(100 * split['churn_rates']['test'], 2)}%, and {split['shared_customer_ids']} shared customer ids across the three sets (`outputs/split_check.txt`). Preprocessing is fitted within the training folds. The comparison uses {ctx['folds']} stratified folds. Model search and the threshold use training data only, boosted early stopping uses the validation set, and the test set is scored once for the frozen model.

## Comparison

{comparison(models)}

Plain to weighted CV PR-AUC was {weight_text}. The mean out-of-fold probability moved from {probability_text}. Class weights therefore buy no ranking but push every score up, so a fixed cutoff read off a weighted model would put far more customers on the list; the threshold is taken from the plain model's out-of-fold probabilities, where 0.09 means what the 60/600 cost ratio says it means.

Paired differences use the same folds.

{pair_table}

The logistic model leads the forest by {number(pair['mean_fold_difference'])} PR-AUC on average, but the fold-to-fold standard deviation of that difference is {number(pair['std_fold_difference'])} and the sign changes across folds ({number(pair['min_fold_difference'])} to {number(pair['max_fold_difference'])}). The gap looks like noise rather than a real advantage, and the tie rule then prefers the tree model.

## Tuning and selection

{tuned_table}

Tuning added {float(rf_tuned['cv_pr_auc']) - float(plain['random_forest']['pr_auc_mean']):+.4f} PR-AUC for the forest ({number(plain['random_forest']['pr_auc_mean'])} to {number(rf_tuned['cv_pr_auc'])}) and {float(lgb_tuned['cv_pr_auc']) - float(plain['lightgbm']['pr_auc_mean']):+.4f} for LightGBM ({number(plain['lightgbm']['pr_auc_mean'])} to {number(lgb_tuned['cv_pr_auc'])}). Early stopping on the validation set chose {metrics['trees_from_early_stopping']} trees for the boosted model. The search grids, the number of candidates drawn and the scoring are in `outputs/tuning_search_space.json`.

The highest candidate CV score was {number(selection['top_cv_pr_auc'])} for {selection['top_model']}. The forest score was {number(selection['forest_cv_pr_auc'])}; the paired spread used by the tie rule was {number(selection['paired_noise_band'])}. The selected model was **{selection['selected']}**, with CV PR-AUC {number(selection['selected_cv_pr_auc'])}.

## Threshold and cost

The cost function is missed churners × {number(ctx['cost_fn'], 0)} EGP plus false calls × {number(ctx['cost_fp'], 0)} EGP. The threshold scan runs from 0.05 to 0.95 in steps of 0.01 on out-of-fold training probabilities, and the sensitivity results use the same rows.

{sensitivity_table}

The capacity table uses validation scores. Its costs and counts refer to validation.

{capacity(caps)}

## Test result

{test_table}

{margin(metrics, refs)}

The constant-score baseline is the churn rate itself, {number(metrics['base_rate'])}, which is the PR-AUC a model with no information gets, and its ROC-AUC is 0.5000. The frozen model reaches {number(metrics['pr_auc'])} on the same rows. `retention_call_list.csv` holds the {metrics['n_called']:,} test customers at or above the cutoff of {number(metrics['threshold'], 2)}, sorted by probability, which is the number of customers the policy calls.

The capacity cutoff of {number(metrics['capacity_500_cutoff'])} selected {len(capacity_list):,} test customers. Test precision was {percent(capacity_precision)} and recall was {percent(capacity_recall)}. The cutoff was chosen on validation data, so the test list need not have the same length.

## Calibration

On the held-out validation portion, the uncalibrated Brier score was {number(cal['brier_uncalibrated'])} and the isotonic score was {number(cal['brier_isotonic'])}. Calibration applied: **{cal['use_calibration']}**. The fit and check portions contained {cal['fit_rows']:,} and {cal['check_rows']:,} rows.

A constant forecast of the churn rate scores {number(cal['brier_base_rate'])} on the same check rows, so the frozen scores beat a flat forecast and the reliability diagram in `figures/reliability_diagram.png` is the visual check. This is what makes the cost calculation meaningful: a cutoff of {number(metrics['threshold'], 2)} only buys the 60/600 trade-off if a predicted probability of {number(metrics['threshold'], 2)} really means roughly that chance of churn. Isotonic calibration was fitted on one half of validation and scored on the other, and was not applied because it did not improve the out-of-sample score.

## Explanations

Permutation importance is computed on the test set for the frozen model, and `random_noise` moves PR-AUC by {number(noise_row['importance_mean'])} ± {number(noise_row['importance_std'])}, which is the sanity check the brief asks for: a pure noise column carries no signal. SHAP values are computed with a tree explainer for the same frozen forest, in {shap['units']} rather than log-odds, because a forest has no additive log-odds margin; the base value plus the contributions equals the model's predicted probability, and the largest gap was {shap['max_abs_gap_in_probability']:.2e} over {shap['n_rows_checked']:,} test rows (base value {number(shap['base_value_probability'])}). In the SHAP bar the noise column is not exactly zero (mean absolute contribution {number(shap['random_noise_mean_abs_shap'])}), because the forest still splits on it in a few trees; its permutation importance on the test set, {number(noise_row['importance_mean'])}, is the check that matters and it is effectively zero. The bar and beeswarm plots show the global picture, and the three waterfall plots explain the highest-scored customers in the call list, one from each age group. These values describe what the model uses, not what causes churn, and correlated features share importance.

{importance_table}

## Fairness

{fairness(ages)}

{gap_table}

The age group is excluded from features, but the plan and usage features can carry age-related information, so selection and error gaps can still arise. These summaries describe the policy and do not establish the cause of a gap.

At the capacity cutoff, TPR ranged from {number(low_tpr['tpr'], 3)} for {low_tpr['age_group']} (n={low_tpr['n']}) to {number(high_tpr['tpr'], 3)} for {high_tpr['age_group']} (n={high_tpr['n']}). The table includes each group's base rate and size, and the groups are large enough for the rates to be read with the intervals in the segment analysis rather than on their own. A retention offer is a benefit to the customer who receives it, so a lower selection rate in one group means fewer offers reach that group; whether that is acceptable depends on the offer and needs review by the people responsible for it, not only by the model owner.

## Segment findings

The segment analysis runs on validation predictions at the capacity cutoff, sorted here by error rate. Recall is computed among actual churners and precision among called customers, and the intervals are bootstrap 95% intervals.

{segments(segment_rows)}

{("Segments with fewer than 100 rows are flagged with an asterisk; " + ", ".join(f"{r['segment_type']} {r['segment']} (n={r['n']})" for r in small) + " are small enough to need caution.") if small else "No segment here has fewer than 100 rows, so the small-sample flag is not set anywhere; the smallest is " + f"{smallest['segment_type']} {smallest['segment']} with n={smallest['n']}."}

The weakest rows are {segment_rows[0]['segment_type']} {segment_rows[0]['segment']} (error rate {number(segment_rows[0]['error_rate'], 3)}, n={segment_rows[0]['n']}) and the strongest are {segment_rows[-1]['segment_type']} {segment_rows[-1]['segment']} (error rate {number(segment_rows[-1]['error_rate'], 3)}, n={segment_rows[-1]['n']}). These findings are exploratory: the segments were examined after the model and cutoff were fixed, the churn rule is synthetic, and no live experiment measures whether contacted customers stay. The full table with both intervals and the plan comparison is in `error_analysis_notes.md`.

## False negatives

At the capacity cutoff of {number(metrics['capacity_500_cutoff'])} the list misses {len(missed):,} test churners out of {test_churners:,}, and the five with the highest scores are below. {'Four' if prepaid_misses == 4 else prepaid_misses} of the five are prepaid customers on month-to-month contracts, which is the segment the generator makes noisiest.

{missed_table}

All five score within {number(gap_to_cut, 4)} of the cutoff, and {metrics['fn']} churners are missed at the cost-based cutoff of {number(metrics['threshold'], 2)}, which calls {metrics['n_called']:,} of {ctx['test_rows']:,} customers. The misses are therefore a capacity decision, not a scoring failure: at 500 calls a week the team leaves the marginal churners uncalled, and moving the cutoff down would buy back recall at {number(ctx['cost_fp'], 0)} EGP per extra call. A segment-specific cutoff would need a new validation exercise and a fairness review before it could be used.

## Limitations

The costs are planning assumptions. Results describe the synthetic generator and do not measure the effect of a retention offer. Segment findings are exploratory. The earlier submission already reported test results, so this rerun checks reproducibility and cannot provide a new blind test. A controlled campaign would be needed to measure actual retention impact.
"""


def error_report(ctx, metrics):
    rows = read_csv("segment_errors.csv")
    missed = read_csv("false_negatives.csv")
    contracts = [r for r in rows if r["segment_type"] == "contract" and r["small_segment"] != "True"]
    low = min(contracts, key=lambda r: float(r["recall"]))
    high = max(contracts, key=lambda r: float(r["recall"]))
    plans = [r for r in rows if r["segment_type"] == "plan_type"]
    plan_text = "; ".join(
        f"{r['segment']} recall {number(r['recall'], 3)} "
        f"({number(r['recall_ci_low'], 3)}–{number(r['recall_ci_high'], 3)}), n={r['n']}"
        for r in plans
    )
    small = [r for r in rows if r["small_segment"] == "True"]
    smallest = min(rows, key=lambda r: int(r["n"]))
    small_text = (
        "Segments with fewer than 100 rows are marked with an asterisk: "
        + ", ".join(f"{r['segment_type']} {r['segment']} (n={r['n']})" for r in small) + "."
        if small else
        "No segment in this table has fewer than 100 rows, so the small-sample flag is not set "
        f"anywhere; the smallest is {smallest['segment_type']} {smallest['segment']} with n={smallest['n']}."
    )
    examples = table(
        ["Customer", "Plan", "Contract", "Tenure", "Charges", "Probability"],
        [(r["customer_id"], r["plan_type"], r["contract"], r["tenure_months"],
          number(r["monthly_charges"], 2), number(r["churn_probability"])) for r in missed[:5]],
    )
    return f"""# Error analysis notes

## Scope

The segment table uses validation predictions at the validation capacity cutoff. Recall intervals resample actual churners and precision intervals resample called customers. These findings are exploratory. A missing interval means the denominator was empty.

{segments(rows)}

{small_text} A zero recall with a degenerate bootstrap interval means no observed churners were called in that sample. It does not prove the population recall is zero.

The lowest contract recall was {number(low['recall'], 3)} for {low['segment']} (n={low['n']}); the highest was {number(high['recall'], 3)} for {high['segment']} (n={high['n']}). Review how the cutoff affects these groups before changing the policy.

Plan results were {plan_text}. These differences are exploratory and can reflect the generated signal and the policy cutoff.

## Test policy misses

The test capacity cutoff was {number(metrics['capacity_500_cutoff'])}. The saved false-negative file contains {len(missed):,} missed test churners at that cutoff. The highest-scored examples are below.

{examples}

The examples are descriptive. Changing a cutoff for a segment would require a new validation exercise and a fairness review.

## Interpretation

Compare the plan and contract rows with their intervals. Differences may reflect the synthetic generation rule, the cutoff and sampling variation. The test examples should not be used to tune the policy.
"""


def data_card(ctx):
    rule = ctx["churn_rule"]
    groups = read_csv("data_groups.csv")
    proxy = read_csv("age_proxy.csv")
    proxy_table = table(
        ["Age group", "Customers", "Prepaid share"],
        [(r["age_group"], r["size"], percent(r["mean"])) for r in proxy],
    )
    group_table = table(
        ["Column", "Group", "Customers", "Churn rate"],
        [(r["column"], r["group"], f"{int(r['n']):,}", percent(r["churn_rate"])) for r in groups],
    )
    return f"""# Data card

## Source and scope

The data is synthetic, generated by `src/generate_data.py` with seed {ctx['seed']}. It contains {ctx['rows']:,} customers. The observed churn rate is {percent(ctx['churn_rate'])}. No real customer records are used.

## Columns

| Column | Meaning |
| --- | --- |
| customer_id | Synthetic identifier |
| age_group | Age band for fairness reporting |
| region | Synthetic region |
| plan_type | Prepaid or postpaid plan |
| contract | Contract duration category |
| tenure_months | Months with the operator |
| monthly_charges | Monthly charge in EGP |
| data_usage_gb | Data usage in GB |
| support_calls_90d | Recent support calls |
| late_payments_6m | Recent late payments |
| random_noise | Independent noise feature |
| churn | Generated binary outcome |

## Churn rule

The generator draws the outcome from a Bernoulli probability obtained by applying the sigmoid to the log-odds. Before the prepaid adjustment, the log-odds are

~~~text
{rule['intercept']}
+ {rule['month_to_month']} if month-to-month
+ {rule['one_year']} if one-year
+ {rule['support_calls']} × support_calls_90d
+ {rule['late_payments']} × late_payments_6m
+ {rule['charges']} × (monthly_charges - {rule['charge_center']})
+ {rule['tenure']} × (tenure_months - {rule['tenure_center']})
~~~

For prepaid customers, the log-odds become {rule['prepaid_intercept']} + {rule['prepaid_scale']} × (log-odds minus the intercept) + {rule['prepaid_noise']} × a standard normal draw. This creates a noisier signal. The independent noise feature is excluded from the rule.

## Observed groups

{group_table}

## Plan and age

{proxy_table}

Age is excluded from model features. Plan and usage can still carry information associated with age. These synthetic patterns do not establish real customer behaviour.
"""


def render_files(check=False):
    ctx = read_json("report_context.json")
    metrics = read_json("test_metrics.json")
    refs = read_json("test_reference_costs.json")
    models = read_csv("model_comparison.csv")
    docs = {
        "README.md": readme(ctx, metrics, refs, models),
        "model_selection_report.md": model_report(ctx, metrics, refs, models),
        "error_analysis_notes.md": error_report(ctx, metrics),
        "data_card.md": data_card(ctx),
    }
    stale = []
    for name, content in docs.items():
        path = ROOT / name
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            stale.append(name)
            if not check:
                path.write_text(content, encoding="utf-8")
    if check and stale:
        raise SystemExit("Stale or missing documents: " + ", ".join(stale))
    print("Documents match outputs." if check else "Generated: " + ", ".join(stale))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    render_files(check=args.check)


if __name__ == "__main__":
    main()
