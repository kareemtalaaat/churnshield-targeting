"""Build the numbers in the reports from outputs/, so the prose cannot drift from the evidence."""

import json
import sys
from pathlib import Path

OUT = Path("outputs")
DOCS = ["README.md", "model_selection_report.md", "error_analysis_notes.md", "data_card.md"]


def read_json(name):
    """Load one JSON file from outputs."""
    return json.loads((OUT / name).read_text())


def read_csv(name):
    """Load one CSV file from outputs as a list of dictionaries."""
    import csv

    with (OUT / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def money(value, digits=0):
    """Format an amount with thousands separators."""
    return f"{float(value):,.{digits}f}"


def pct(value, digits=1):
    """Format a share as a percentage."""
    return f"{100 * float(value):.{digits}f}%"


def headline():
    """The one paragraph every document has to agree on."""
    metrics = read_json("test_metrics.json")
    refs = read_json("test_reference_costs.json")
    test = refs["reference_costs_test"]
    policy = refs["policy_cost_at_threshold"]
    half = refs["policy_cost_at_0_50"]
    return (
        f"On the {int(test['n_churners']) + int(test['n_non_churners']):,} test customers the base rate is "
        f"{pct(metrics['base_rate'])} ({int(test['n_churners']):,} churners). The cost-optimal threshold is "
        f"**{metrics['threshold']}**, which calls {int(metrics['n_called']):,} customers "
        f"({pct(metrics['n_called'] / (int(test['n_churners']) + int(test['n_non_churners'])))}), catches "
        f"{int(metrics['tp']):,} of the {int(test['n_churners']):,} churners (recall {pct(metrics['recall'])}) "
        f"at precision {pct(metrics['precision'])}, and costs **{money(policy['cost_egp'])} EGP** "
        f"({money(policy['cost_per_customer'], 2)} EGP per customer). The same test rows cost "
        f"{money(test['call_nobody_egp'])} EGP to call nobody and {money(test['call_everyone_egp'])} EGP to call "
        f"everyone, and {money(half['cost_egp'])} EGP at a plain 0.50 threshold. All five figures are measured on "
        f"the test set, the same rows the policy is scored on."
    )


def sensitivity():
    """The 3/6/10 cost sensitivity, on out-of-fold training predictions."""
    rows = read_csv("threshold_sensitivity.csv")
    lines = [
        "| Cost per missed churner | Cost per call | Best threshold | Share called | Recall | Expected cost (out-of-fold training) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {money(row['cost_per_missed_churner_egp'])} EGP | {money(row['cost_per_call_egp'])} EGP | "
            f"{row['best_threshold']} | {pct(row['share_called'])} | {pct(row['recall_at_threshold'])} | "
            f"{money(row['expected_cost_egp'])} EGP |"
        )
    lines.append("")
    lines.append(
        "These are out-of-fold training costs, which is where the threshold is chosen. They are not "
        "comparable with the test-set policy cost above, which is why the two tables are kept apart."
    )
    return "\n".join(lines)


def comparison():
    """The model comparison on the shared stratified folds."""
    rows = read_csv("model_comparison.csv")
    lines = [
        "| Model | Imbalance | PR-AUC (mean ± sd) | ROC-AUC (mean ± sd) | Fit time (s) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['imbalance']} | {float(row['pr_auc_mean']):.4f} ± "
            f"{float(row['pr_auc_std']):.4f} | {float(row['roc_auc_mean']):.4f} ± {float(row['roc_auc_std']):.4f} | "
            f"{float(row['fit_seconds']):.2f} |"
        )
    return "\n".join(lines)


def fairness():
    """The fairness gaps for both policies."""
    gaps = read_json("fairness_gaps.json")
    lines = [
        "| Policy | Threshold | Demographic parity difference | Disparate impact ratio | Equal opportunity difference |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in gaps:
        lines.append(
            f"| {row['policy']} | {row['threshold']:.4f} | {row['demographic_parity_difference']:.4f} | "
            f"{row['disparate_impact_ratio']:.4f} | {row['equal_opportunity_difference']:.4f} |"
        )
    return "\n".join(lines)


def capacity():
    """The capacity table: what a fixed number of calls costs and catches."""
    rows = read_csv("capacity_analysis.csv")
    lines = [
        "| Calls | Share of customers | Precision | Recall | Expected cost (test) | Cost per customer | Probability cutoff |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['calls']} | {pct(row['share_of_customers'])} | {pct(row['precision'])} | {pct(row['recall'])} | "
            f"{money(row['expected_cost_egp'])} EGP | {money(row['cost_per_customer_egp'])} EGP | "
            f"{float(row['probability_cutoff']):.4f} |"
        )
    return "\n".join(lines)


def data_check():
    """Base rates by age band and plan, recomputed from the generated dataset."""
    rows = read_csv("../data/customers.csv") if False else None
    import csv

    path = Path("data/customers.csv")
    with path.open(newline="") as handle:
        data = list(csv.DictReader(handle))
    lines = ["| Segment | Customers | Churn rate |", "| --- | --- | --- |"]
    for column in ["age_group", "plan_type", "contract"]:
        groups = {}
        for row in data:
            groups.setdefault(row[column], []).append(int(row["churn"]))
        for name in sorted(groups):
            values = groups[name]
            lines.append(f"| {name} | {len(values):,} | {pct(sum(values) / len(values))} |")
    return "\n".join(lines)


def plan_segments():
    """Prepaid against postpaid inside the shipped call list, which is what the file can prove."""
    rows = read_csv("retention_call_list.csv")
    lines = ["| Plan | Customers called | Share of the list | Churn rate among called | Precision |",
             "| --- | --- | --- | --- | --- |"]
    for plan in ["prepaid", "postpaid"]:
        part = [row for row in rows if row["plan_type"] == plan]
        churners = [row for row in part if row["actual_churn"] == "1"]
        lines.append(
            f"| {plan} | {len(part):,} | {pct(len(part) / len(rows))} | "
            f"{pct(len(churners) / len(part))} | {pct(len(churners) / len(part))} |"
        )
    lines.append("")
    lines.append(
        "This table describes the shipped list at the cost-optimal threshold, not the whole test "
        "set: every row in it was called, so recall against all churners is reported in the "
        "segment table instead."
    )
    return "\n".join(lines)


def margin():
    """The margin over the baseline, stated explicitly, from outputs/."""
    metrics = read_json("test_metrics.json")
    refs = read_json("test_reference_costs.json")
    test = refs["reference_costs_test"]
    rows = read_csv("model_comparison.csv")
    baseline = [row for row in rows if row["model"] == "baseline_prior"][0]
    lift = metrics["pr_auc"] - float(baseline["pr_auc_mean"])
    saving = test["call_everyone_egp"] - metrics["expected_cost_egp"]
    return (
        f"**Margin over the baseline.** The prior baseline scores PR-AUC "
        f"{float(baseline['pr_auc_mean']):.4f} on the cross-validated folds; the shipped model scores "
        f"{metrics['pr_auc']:.4f} on the test set, a margin of **{lift:+.4f} PR-AUC**. In money, the policy "
        f"costs {money(metrics['expected_cost_egp'])} EGP against {money(test['call_everyone_egp'])} EGP for "
        f"calling everyone and {money(test['call_nobody_egp'])} EGP for calling nobody, so it saves "
        f"**{money(saving)} EGP** against the cheaper of the two naive policies, on the same test rows."
    )


def fairness_age():
    """The per-age-group fairness table for both policies, straight from outputs."""
    rows = read_csv("fairness_by_age.csv")
    lines = [
        "| Policy | Threshold | Group | n | Base rate | Selection rate | TPR | FPR |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['policy']} | {float(row['threshold_used']):.4f} | {row['age_group']} | {row['n']} | "
            f"{float(row['base_rate']):.3f} | {float(row['selection_rate']):.3f} | {float(row['tpr']):.3f} | "
            f"{float(row['fpr']):.3f} |"
        )
    return "\n".join(lines)


BLOCKS = {
    "headline": headline,
    "capacity2": capacity,
    "sensitivity": sensitivity,
    "comparison": comparison,
    "fairness": fairness,
    "fairness_age": fairness_age,
    "margin": margin,
    "data_check": data_check,
    "plan_segments": plan_segments,
    "capacity": capacity,
}


def rewrite(text, name, body):
    """Replace one generated block in a document, and report whether it changed."""
    start = f"<!-- numbers:{name}:begin -->"
    end = f"<!-- numbers:{name}:end -->"
    if start not in text or end not in text:
        return text, False
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{start}\n{body}\n{end}{tail}", True


def main():
    """Rewrite every generated block in the four documents, or check they are current."""
    check = "--check" in sys.argv
    stale = []
    for doc in DOCS:
        path = Path(doc)
        if not path.exists():
            continue
        text = path.read_text()
        original = text
        for name, builder in BLOCKS.items():
            text, _ = rewrite(text, name, builder())
        if text != original:
            stale.append(doc)
            if not check:
                path.write_text(text)
    if check:
        if stale:
            print("stale numbers in:", ", ".join(stale))
            print("run python -m src.report_numbers")
            sys.exit(1)
        print("every generated block matches outputs/")
        return
    print("updated:", ", ".join(stale) if stale else "nothing to change")


if __name__ == "__main__":
    main()
