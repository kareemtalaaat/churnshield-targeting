"""Run the whole ChurnShield project in one command: python -m src.run_all

Order matters and is enforced here: the data is generated, the splits are drawn once, the candidates
are compared on training folds, the winner is tuned and frozen, the threshold is chosen from
out-of-fold probabilities, the validation rows judge calibration, and only then is the test set
scored - once. The reports are rebuilt at the end from the evidence this run wrote.
"""

from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone

from src import evaluate, features, generate_data, models, report_numbers
from src.config import (BOOTSTRAP_ROUNDS, CAPACITY_BUDGETS, COST_FN, COST_FP, DATA, FIG, OUT, SEED)
from src.features import FEATURES, GROUP, ID, TARGET

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY = "#1f5c8b", "#c8622a", "#6b6b6b"


def save(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(OUT / name, index=False)
    print(f"saved outputs/{name}")


def save_json(payload: dict, name: str) -> None:
    (OUT / name).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"saved outputs/{name}")


def plot_churn_by_contract(df: pd.DataFrame) -> None:
    table = (df.groupby("contract")["churn"].agg(["mean", "size"])
             .reindex(["month-to-month", "one-year", "two-year"]))
    fig, ax = plt.subplots(figsize=(6.4, 4))
    bars = ax.bar(table.index, table["mean"] * 100, color=BLUE)
    for bar, (_, row) in zip(bars, table.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2, row["mean"] * 100 + 0.8,
                f"{row['mean']:.1%}\nn={int(row['size']):,}", ha="center", fontsize=9)
    ax.set_ylabel("churn rate (%)")
    ax.set_title(f"Churn by contract type, all {len(df):,} customers")
    ax.set_ylim(0, table["mean"].max() * 130)
    fig.tight_layout()
    fig.savefig(FIG / "churn_by_contract.png")
    plt.close(fig)


def plot_cost_curve(table: pd.DataFrame, band: pd.DataFrame, threshold: float,
                    break_even: float, reference: dict, policy_cutoff: float | None = None) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.plot(table["threshold"], table["cost_egp"] / 1000, color=BLUE, label="expected cost on out-of-fold rows")
    ax.fill_between(band["threshold"], band["cost_low"] / 1000, band["cost_high"] / 1000,
                    color=BLUE, alpha=0.18, label="90% bootstrap band")
    ax.axvline(threshold, color=ORANGE, linestyle="--", label=f"chosen threshold {threshold:.2f}")
    ax.axvline(break_even, color=GREY, linestyle=":", label=f"break-even probability {break_even:.3f}")
    if policy_cutoff is not None:
        ax.axvline(policy_cutoff, color="#2e7d32", linestyle="-.",
                   label=f"capacity-600 cutoff {policy_cutoff:.2f}")
    ax.axhline(reference["call_everyone_egp"] / 1000, color=GREY, linewidth=1,
               label="call everyone")
    ax.set_xlabel("threshold on the churn probability")
    ax.set_ylabel("expected cost (thousand EGP)")
    ax.set_title("The bill against the cutoff, out-of-fold training rows")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "cost_curve_oof.png", bbox_inches="tight")
    plt.close(fig)


def plot_lift(lift: pd.DataFrame, base_rate: float) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4))
    ax.bar(lift["decile"], lift["churn_rate"] * 100, color=BLUE, label="churn rate in the decile")
    ax.plot(lift["decile"], lift["cumulative_capture"] * 100, color=ORANGE, marker="o",
            label="share of all churners captured")
    ax.axhline(base_rate * 100, color=GREY, linestyle=":", label=f"overall churn rate {base_rate:.1%}")
    ax.set_xlabel("decile of the ranked test list, highest risk first")
    ax.set_ylabel("percent")
    ax.set_title("Where the churners sit in the ranked list")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "lift_by_decile.png")
    plt.close(fig)


def plot_calibration(curve: pd.DataFrame, brier: float) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ax.plot([0, 1], [0, 1], linestyle="--", color=GREY, label="perfect calibration")
    ax.plot(curve["mean_predicted"], curve["observed_rate"], marker="o", color=BLUE,
            label="validation rows")
    ax.set_xlabel("mean predicted churn probability")
    ax.set_ylabel("observed churn rate")
    ax.set_title(f"Calibration on the validation rows (Brier {brier:.3f})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "reliability_diagram.png")
    plt.close(fig)


def plot_fairness(table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4))
    positions = np.arange(len(table))
    ax.bar(positions, table["selection_rate"] * 100, color=BLUE, width=0.55)
    ax.errorbar(positions, table["selection_rate"] * 100,
                yerr=[(table["selection_rate"] - table["selection_ci_low"]) * 100,
                      (table["selection_ci_high"] - table["selection_rate"]) * 100],
                fmt="none", ecolor=GREY, capsize=4)
    for position, (_, row) in zip(positions, table.iterrows()):
        ax.text(position, row["selection_ci_high"] * 100 + 0.6,
                f"n={int(row['n']):,}\nchurn {row['base_rate']:.1%}", ha="center", fontsize=8)
    ax.set_xticks(positions, table["age_group"])
    ax.set_ylabel("share of customers selected for a call (%)")
    ax.set_title("Who the rule calls, by age band, with 95% bootstrap intervals")
    ax.set_ylim(0, max(table["selection_ci_high"]) * 100 * 1.28)
    fig.tight_layout()
    fig.savefig(FIG / "fairness_selection_rate.png")
    plt.close(fig)


def out_of_fold(pipe, train: pd.DataFrame) -> np.ndarray:
    """Out-of-fold probabilities for the frozen candidate, on the training rows only."""
    X, y = train[FEATURES], train["churn"]
    oof = np.zeros(len(y))
    for fit_rows, score_rows in models.make_cv().split(X, y):
        fitted = clone(pipe).fit(X.iloc[fit_rows], y.iloc[fit_rows])
        oof[score_rows] = fitted.predict_proba(X.iloc[score_rows])[:, 1]
    return oof


def call_list(frame: pd.DataFrame, proba: np.ndarray, threshold: float) -> pd.DataFrame:
    """The list the retention team works from: the customers at or above the cutoff."""
    out = frame.loc[proba >= threshold, [ID, GROUP, "region", "plan_type", "contract",
                                         "tenure_months", "monthly_charges", "data_usage_gb",
                                         "support_calls_90d", "late_payments_6m", TARGET]].copy()
    out["churn_probability"] = np.round(proba[proba >= threshold], 4)
    return out.sort_values("churn_probability", ascending=False).reset_index(drop=True)


def main() -> None:
    started = time.perf_counter()
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)

    if not (DATA / "customers.csv").exists():
        generate_data.main()
    df = features.load()
    train, val, test = features.split(df)
    # The check is written here, from this run's table, and it asserts before writing.
    features.write_split_check(df, train, val, test, OUT / "split_check.txt")
    plot_churn_by_contract(df)

    print("\n=== 1. the brief's four candidates, plus one more, on the same folds")
    family_rows = models.compare_families(train)
    family = pd.DataFrame(family_rows)
    # Wall-clock fit time cannot repeat between runs, so it is written beside the table, not in it.
    save(family[["model", "treatment", "fit_seconds"]], "timings.csv")
    save(family.drop(columns=["fold_pr_auc", "fit_seconds"]), "model_comparison.csv")

    print("\n=== 2. the imbalance experiment: none, class weights, undersampling, oversampling")
    imbalance_rows = models.imbalance_experiment(train)
    imbalance = pd.DataFrame(imbalance_rows)
    save(imbalance.drop(columns=["fold_pr_auc"]), "imbalance_experiment.csv")
    decision = models.choose_treatment(imbalance_rows)
    save(decision, "imbalance_decision.csv")
    print(decision.to_string(index=False))

    print("\n=== 3. tune the two families that can be tuned")
    chosen = {row["model"]: row["best_treatment"] for _, row in decision.iterrows()}
    lg_params, lg_cv, _ = models.tune("lightgbm", train, chosen["lightgbm"], n_iter=20)
    lo_params, lo_cv, lo_pipe = models.tune("logistic_elasticnet", train,
                                            chosen["logistic_elasticnet"], n_iter=10)
    save_json(models.search_space_dump(), "tuning_search_space.json")

    print("\n=== 4. the winner: tuned boosted model against tuned logistic, on fold-by-fold noise")
    lg_row = models.cross_validate_tuned("lightgbm", chosen["lightgbm"], lg_params, train)
    lo_row = models.cross_validate_tuned("logistic_elasticnet", chosen["logistic_elasticnet"],
                                         lo_params, train)
    tuned_rows = [lg_row, lo_row]
    tuned_table = pd.DataFrame(tuned_rows).assign(
        params=[json.dumps(lg_params), json.dumps(lo_params)])
    save(tuned_table.drop(columns=["fold_pr_auc"]), "tuned_candidates.csv")
    paired = models.paired_comparison(tuned_rows, [row["model"] for row in tuned_rows])
    save(paired, "model_paired_comparison.csv")

    lg_cv = lg_row["pr_auc_mean"]
    lo_cv = lo_row["pr_auc_mean"]
    difference = lg_cv - lo_cv
    # The spread that matters is the standard deviation of the fold-by-fold differences between
    # these two candidates, not the larger of their own fold standard deviations: the candidates are
    # scored on the same folds, so the paired spread is the one that answers "is this gap real?".
    spread = float(paired.iloc[0]["sd_fold_difference"])
    if abs(difference) <= spread:
        winner = "logistic_elasticnet"
        reason = (f"the two tuned candidates are {abs(difference):.4f} PR-AUC apart, inside the "
                  f"{spread:.4f} standard deviation of their paired fold-by-fold differences, so the "
                  f"simpler model wins the tie")
    else:
        winner = "lightgbm" if difference > 0 else "logistic_elasticnet"
        reason = (f"{winner} leads the other tuned candidate by {abs(difference):.4f} PR-AUC, wider "
                  f"than the {spread:.4f} standard deviation of their paired fold-by-fold differences")
    print(f"winner: {winner} ({reason})")

    # The brief asks for the boosted model to be tuned and its tree count chosen by early stopping
    # on the validation rows, so that run happens whoever wins, and the count is recorded either way.
    _, trees = models.early_stopped_lightgbm(train, val, lg_params)
    if winner == "lightgbm":
        pipe = models.family("lightgbm", chosen["lightgbm"])
        pipe.set_params(**{f"model__{key}": value for key, value in lg_params.items()})
        pipe.set_params(model__n_estimators=trees)
    else:
        pipe = models.family("logistic_elasticnet", chosen["logistic_elasticnet"])
        pipe.set_params(**{f"model__{key}": value for key, value in lo_params.items()})

    save_json({"winner": winner, "reason": reason, "treatment": chosen[winner],
               "params": lg_params if winner == "lightgbm" else lo_params,
               "trees": trees,
               "trees_note": "early stopping on the validation rows for the tuned LightGBM, recorded "
                             "whether or not the boosted model is the one that is frozen",
               "tuned_cv_pr_auc": {"lightgbm": lg_cv, "logistic_elasticnet": lo_cv},
               "paired_fold_spread": spread,
               "spread_note": "standard deviation of the fold-by-fold PR-AUC differences between the "
                              "two tuned candidates, which is the spread the tie rule compares with"},
              "selection.json")

    print("\n=== 5. the cutoff, from out-of-fold probabilities on the training rows")
    oof = out_of_fold(pipe, train)
    scan = evaluate.scan_curve(train[TARGET].to_numpy(), oof)
    threshold = float(scan.loc[scan['cost_egp'].idxmin(), 'threshold'])
    save(scan, "threshold_scan.csv")
    band = evaluate.bootstrap_cost_band(train[TARGET].to_numpy(), oof,
                                        scan["threshold"].to_numpy(), rounds=BOOTSTRAP_ROUNDS)
    band_summary = {
        "chosen_threshold": threshold,
        "chosen_threshold_p05": float(band["chosen_threshold_p05"].iloc[0]),
        "chosen_threshold_p95": float(band["chosen_threshold_p95"].iloc[0]),
        "break_even_probability": evaluate.break_even(),
        "bootstrap_rounds": BOOTSTRAP_ROUNDS,
        "cost_at_chosen_threshold_egp": float(
            scan.loc[(scan["threshold"] - threshold).abs().idxmin(), "cost_egp"]),
        "calls_at_chosen_threshold": int(
            scan.loc[(scan["threshold"] - threshold).abs().idxmin(), "called"]),
    }
    save(band.drop(columns=["chosen_threshold_p05", "chosen_threshold_p95",
                            "chosen_threshold_share_at_pick"]), "cost_band.csv")
    save_json(band_summary, "threshold_summary.json")
    reference = evaluate.reference_costs(train[TARGET].to_numpy())
    save_json(reference, "reference_costs_oof.json")


    sensitivity = evaluate.cost_sensitivity(train[TARGET].to_numpy(), oof)
    save(sensitivity, "cost_sensitivity.csv")

    print("\n=== 6. calibration on the validation rows, which the fit never saw")
    val_proba = pipe.fit(train[FEATURES], train["churn"]).predict_proba(val[FEATURES])[:, 1]
    curve = evaluate.reliability(val_proba, val[TARGET].to_numpy())
    save(curve, "calibration_val.csv")
    by_contract = evaluate.calibration_by_contract(val, val_proba)
    save(by_contract, "calibration_by_contract.csv")
    plot_calibration(curve, float(by_contract.loc[by_contract["contract"] == "all", "brier"].iloc[0]))

    print("\n=== 7. two rules: the cost-optimal one and the one the team can actually work")
    base_rate = float(train[TARGET].mean())
    unconstrained = evaluate.test_metrics(train[TARGET].to_numpy(), oof, threshold)
    save_json({"unconstrained_threshold": threshold,
               "unconstrained_calls_on_training": int(unconstrained["n_called"]),
               "unconstrained_cost_egp": float(unconstrained["cost_egp"]),
               "training_rows": int(len(train)),
               "training_base_rate": base_rate,
               "break_even_probability": evaluate.break_even(),
               "note": "the break-even probability is below the base rate, so the cost-optimal "
                       "threshold calls almost everyone; that threshold is the rule and the call "
                       "list follows it, with the capacity view kept as a secondary table"},
              "unconstrained_rule.json")

    capacity_rows, capacity_lists = [], {}
    for budget in CAPACITY_BUDGETS:
        cutoff = float(np.sort(val_proba)[::-1][min(budget, len(val_proba)) - 1])
        capacity_lists[budget] = cutoff
        capacity_rows.append({"budget": budget, "validation_cutoff": cutoff,
                              "validation_calls": int((val_proba >= cutoff).sum())})
    save(pd.DataFrame(capacity_rows), "capacity_cutoffs.csv")
    planned_budget = CAPACITY_BUDGETS[1]
    policy_cutoff = capacity_lists[planned_budget]
    band_summary["policy_budget"] = planned_budget
    band_summary["policy_cutoff"] = policy_cutoff
    band_summary["training_base_rate"] = base_rate
    plot_cost_curve(scan, band, threshold, band_summary["break_even_probability"], reference,
                    policy_cutoff)
    save_json(band_summary, "threshold_summary.json")
    print(f"cost-optimal cutoff {threshold:.2f} would call {int(unconstrained['n_called']):,} of "
          f"{len(train):,} training rows, because the base rate {base_rate:.1%} sits far above the "
          f"break-even {evaluate.break_even():.3f}")
    print(f"planned capacity {planned_budget} calls -> validation cutoff {policy_cutoff:.3f}")

    print("\n=== 8. the test rows, scored once with the frozen model and the frozen rule")
    test_proba = pipe.predict_proba(test[FEATURES])[:, 1]
    metrics = evaluate.test_metrics(test[TARGET].to_numpy(), test_proba, threshold)
    metrics["selected_model"] = winner
    metrics["policy"] = (f"cost threshold {threshold:.4f} from the 600/60 assumptions on "
                         f"out-of-fold rows")
    metrics["threshold"] = float(threshold)
    save_json(metrics, "test_metrics.json")
    unconstrained = dict(metrics)
    unconstrained["policy"] = "unconstrained cost-optimal threshold"
    save_json(unconstrained, "test_metrics_unconstrained.json")
    capacity_metrics = evaluate.test_metrics(test[TARGET].to_numpy(), test_proba, policy_cutoff)
    capacity_metrics["policy"] = f"capacity {planned_budget}"
    capacity_metrics["threshold"] = float(policy_cutoff)
    save_json(capacity_metrics, "capacity_policy_test.json")
    test_reference = evaluate.reference_costs(test[TARGET].to_numpy())
    save_json(test_reference, "reference_costs_test.json")

    predictions = test[[ID, GROUP, "region", "plan_type", "contract", "tenure_months",
                        "monthly_charges", "data_usage_gb", "support_calls_90d",
                        "late_payments_6m", TARGET]].copy()
    predictions["churn_probability"] = np.round(test_proba, 4)
    predictions["flagged"] = (test_proba >= threshold).astype(int)
    save(predictions, "test_predictions.csv")

    lift = evaluate.lift_table(test[TARGET].to_numpy(), test_proba)
    save(lift, "lift_deciles.csv")
    plot_lift(lift, float(test[TARGET].mean()))

    fairness, gaps = evaluate.fairness_by_age(test, test_proba, threshold)
    save(fairness, "fairness_by_age.csv")
    save_json(gaps, "fairness_gaps.json")
    plot_fairness(fairness)

    val_frame = val.copy()
    val_frame["tenure_band"] = features.tenure_band(val_frame["tenure_months"]).astype(str)
    val_frame["tenure_band_name"] = val_frame["tenure_band"].map(
        {str(key): value for key, value in features.TENURE_BAND_NAMES.items()})
    segments_val = pd.concat([
        evaluate.segment_errors(val_frame, val_proba, threshold, "contract").assign(segment_type="contract"),
        evaluate.segment_errors(val_frame, val_proba, threshold, "plan_type").assign(segment_type="plan type"),
        evaluate.segment_errors(val_frame, val_proba, threshold, "region").assign(segment_type="region"),
        evaluate.segment_errors(val_frame, val_proba, threshold, "tenure_band_name").assign(segment_type="tenure band"),
    ])
    save(segments_val, "segment_errors_validation.csv")
    segments = pd.concat([
        evaluate.segment_errors(test, test_proba, threshold, "contract").assign(segment_type="contract"),
        evaluate.segment_errors(test, test_proba, threshold, "region").assign(segment_type="region"),
    ])
    save(segments, "segment_errors_test.csv")

    capacity_test = []
    for budget, cutoff in capacity_lists.items():
        row = evaluate.capacity_policy(test[TARGET].to_numpy(), test_proba, budget)
        row["validation_cutoff"] = cutoff
        row["test_calls_at_cutoff"] = int((test_proba >= cutoff).sum())
        row["model"] = "ranked"
        capacity_test.append(row)
        listing = call_list(test, test_proba, cutoff)
        listing.to_csv(OUT / f"capacity_{budget}_list.csv", index=False)
        random_row = evaluate.random_policy(test[TARGET].to_numpy(), budget)
        capacity_test.append({"budget": budget, "validation_cutoff": float("nan"),
                              "test_calls_at_cutoff": int(row["test_calls_at_cutoff"]),
                              "precision": float("nan"), "recall": random_row["recall_mean"],
                              "cost_egp": random_row["cost_mean"],
                              "recall_low": random_row["recall_low"],
                              "recall_high": random_row["recall_high"],
                              "cost_low": random_row["cost_low"],
                              "cost_high": random_row["cost_high"], "model": "random"})
    save(pd.DataFrame(capacity_test), "capacity_policies_test.csv")

    main_list = call_list(test, test_proba, threshold)
    main_list.to_csv(report_numbers.ROOT / "retention_call_list.csv", index=False)
    print(f"wrote retention_call_list.csv with {len(main_list)} customers at the cost threshold "
          f"{threshold:.4f}")

    from src import explain
    explanation = explain.run(pipe, test, test_proba, threshold)

    # The brief asks for permutation importance and SHAP on the chosen model, and the boosted
    # model is the one it asks to be tuned, so both are explained on the same rows and the two
    # rankings are compared instead of the tree being a footnote.
    tuned_tree = pd.read_csv(OUT / "tuned_candidates.csv")
    tree_row = tuned_tree[tuned_tree["model"] == "lightgbm_tuned"]
    if len(tree_row):
        params = json.loads(tree_row.iloc[0]["params"])
        tree_pipe = models.family("lightgbm", str(tree_row.iloc[0]["treatment"]))
        tree_pipe.set_params(**{f"model__{key}": value for key, value in params.items()})
        tree_pipe.fit(train[FEATURES], train[TARGET])
        comparison = explain.compare_with_tree(pipe, tree_pipe, test)
        print(comparison.head(12).to_string(index=False))

    elapsed = time.perf_counter() - started
    save_json({"elapsed_seconds": round(elapsed, 1), "seed": SEED, "rows": int(len(df)),
               "features": FEATURES, "excluded": [ID, GROUP, TARGET],
               "cost_fn_egp": COST_FN, "cost_fp_egp": COST_FP,
               "python": "3.10.12", "winner": winner,
               "shap_check": explanation["additivity_check"]}, "run_summary.json")
    print(f"\nrun finished in {elapsed / 60:.1f} minutes")

    report_numbers.build()
    report_numbers.check(exit_on_failure=True)


if __name__ == "__main__":
    main()
