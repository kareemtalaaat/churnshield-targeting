"""Run the whole ChurnShield project in the documented order. python -m src.run_all Model and threshold are frozen on the training and validation sets before the test set is opened, and the test set is scored exactly once."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict

from src import data, evaluate, generate_data, models, report_evidence, report_numbers, shap_plots
from src.config import COST_FN, COST_FP, FIG, OUT, SEED
from src.data import GROUP, ID, TARGET


def plot_reliability(curves: dict, path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="perfect calibration")
    for label, curve in curves.items():
        ax.plot(curve["mean_predicted"], curve["fraction_positive"], marker="o", label=label)
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed churn rate")
    ax.set_title("ChurnShield reliability diagram (validation set)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_permutation(table: pd.DataFrame, path) -> None:
    """Horizontal bars of permutation importance on the test set, with error bars."""
    ordered = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(ordered["feature"], ordered["importance_mean"], xerr=ordered["importance_std"],
            color="#2f6fb0")
    ax.set_xlabel("drop in PR-AUC when the column is shuffled")
    ax.set_title("Permutation importance on the test set")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def capacity_analysis(val_frame: pd.DataFrame, proba: np.ndarray, threshold: float) -> pd.DataFrame:
    """What the team can actually do: cost and recall for a fixed number of calls. Reported on the validation set, never on the test set."""
    y = val_frame[TARGET].to_numpy()
    order = np.argsort(-proba)
    rows = []
    for capacity in (250, 500, 1000, 2000):
        idx = order[:capacity]
        tp = int(y[idx].sum())
        fp = int(capacity - tp)
        fn = int(y.sum() - tp)
        cost = fn * COST_FN + fp * COST_FP
        rows.append(
            {
                "calls": capacity, "share_of_customers": capacity / len(y),
                "precision": tp / capacity, "recall": tp / max(int(y.sum()), 1),
                "expected_cost_egp": float(cost),
                "cost_per_customer_egp": float(cost / len(y)),
                "probability_cutoff": float(proba[order][capacity - 1]),
                "uses_cost_optimal_threshold": False,
            }
        )
    idx = np.where(proba >= threshold)[0]
    tp = int(y[idx].sum())
    fp = int(len(idx) - tp)
    fn = int(y.sum() - tp)
    rows.append(
        {
            "calls": int(len(idx)), "share_of_customers": len(idx) / len(y),
            "precision": tp / max(len(idx), 1), "recall": tp / max(int(y.sum()), 1),
            "expected_cost_egp": float(fn * COST_FN + fp * COST_FP),
            "cost_per_customer_egp": float((fn * COST_FN + fp * COST_FP) / len(y)),
            "probability_cutoff": threshold,
            "uses_cost_optimal_threshold": True,
        }
    )
    return pd.DataFrame(rows)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    if not (data.DATA / "customers.csv").exists():
        generate_data.main()
    df = data.load()
    train, val, test = data.split(df)

    print("\n=== candidate comparison, plain ===")
    plain = models.compare(train, imbalance=False)
    print("\n=== candidate comparison, with class weights ===")
    weighted = models.compare(train, imbalance=True)
    pd.DataFrame(plain + weighted).to_csv(OUT / "model_comparison.csv", index=False)
    paired = models.paired_comparison(plain, ["logistic", "random_forest", "lightgbm"])
    paired.to_csv(OUT / "model_paired_comparison.csv", index=False)
    print("\nfold-by-fold differences between the three real candidates:")
    print(paired.round(4).to_string(index=False))

    print("\n=== tuning the boosted model (randomized search on training, trees by early stopping) ===")
    lgb_params, lgb_cv = models.tune_lightgbm(train)
    lgb_pipe, best_iter = models.fit_with_early_stopping(train, val, lgb_params)

    print("\n=== tuning the random forest (randomized search on training) ===")
    rf_params, rf_cv, rf_pipe = models.tune_random_forest(train)

    tuned = pd.DataFrame(
        [
            {"model": "lightgbm_tuned", "cv_pr_auc": lgb_cv, "params": json.dumps(lgb_params),
             "note": f"early stopping picked {best_iter} trees on the validation set"},
            {"model": "random_forest_tuned", "cv_pr_auc": rf_cv, "params": json.dumps(rf_params),
             "note": f"randomized search, {models.search_spaces()['random_forest_n_iter']} candidates"},
            {"model": "logistic", "cv_pr_auc": plain[1]["pr_auc_mean"],
             "params": "{}", "note": "untuned baseline of the linear family"},
        ]
    ).sort_values("cv_pr_auc", ascending=False)
    tuned.to_csv(OUT / "tuned_candidates.csv", index=False)
    print(tuned.to_string(index=False))
    (OUT / "tuning_search_space.json").write_text(json.dumps(models.search_spaces(), indent=2) + "\n")
    print("tuning search spaces written to outputs/tuning_search_space.json")

                                                                                  
                                                                           
                                                                                 
                                                                           
    ranked = tuned.sort_values("cv_pr_auc", ascending=False).reset_index(drop=True)
    top_name, top_score = ranked.iloc[0]["model"], float(ranked.iloc[0]["cv_pr_auc"])
    rf_score = float(tuned.loc[tuned["model"] == "random_forest_tuned", "cv_pr_auc"].iloc[0])
    noise_band = float(paired["std_fold_difference"].max())
    if top_name != "random_forest_tuned" and abs(top_score - rf_score) <= noise_band:
        selected = "random_forest_tuned"
        print(f"\nselection: {top_name} leads on CV PR-AUC by {top_score - rf_score:.4f}, "
              f"inside the fold-to-fold spread of {noise_band:.4f}, so it is a tie and the "
              f"tie goes to the tree model: {selected}")
    else:
        selected = top_name
        print(f"\nselected model: {selected} (highest cross-validated PR-AUC, gap "
              f"{top_score - rf_score:.4f} against the random forest)")
    X_train = train.drop(columns=[TARGET, ID, GROUP])
    y_train = train[TARGET].to_numpy()
    if selected == "random_forest_tuned":
        pipe = rf_pipe
    elif selected == "logistic":
        pipe = models.candidates()["logistic"].fit(X_train, y_train)
    else:
        pipe = lgb_pipe
    print("\n=== out-of-fold probabilities on the training set, for the threshold ===")
    oof = cross_val_predict(
        pipe, X_train, y_train, cv=models.make_cv(), method="predict_proba", n_jobs=1
    )[:, 1]

    threshold, scan = evaluate.best_threshold(y_train, oof)
    scan.to_csv(OUT / "threshold_scan.csv", index=False)
    refs = evaluate.reference_costs(y_train)
    (OUT / "threshold_reference_costs.json").write_text(json.dumps(refs, indent=2) + "\n")
    print(f"reference costs on the training set: {refs}")
    sensitivity = []
    for cost_fn in (300.0, 600.0, 1200.0):
        t, table = evaluate.best_threshold(y_train, oof, cost_fn=cost_fn, cost_fp=COST_FP)
        row = table.loc[table["threshold"] == t].iloc[0]
        sensitivity.append(
            {"cost_per_missed_churner_egp": cost_fn, "cost_per_call_egp": COST_FP,
             "best_threshold": t, "expected_cost_egp": float(row["cost_egp"]),
             "share_called": float((row["tp"] + row["fp"]) / len(y_train)),
             "recall_at_threshold": float(row["tp"] / max(row["tp"] + row["fn"], 1))}
        )
    sensitivity = pd.DataFrame(sensitivity)
    sensitivity.to_csv(OUT / "threshold_sensitivity.csv", index=False)
    print(sensitivity.round(4).to_string(index=False))
    print(f"cost-optimal threshold {threshold:.2f} on out-of-fold training probabilities "
          f"(the scan runs 0.01 to 0.95)")

    print("\n=== calibration, decided on the validation set ===")
    X_val = val.drop(columns=[TARGET, ID, GROUP])
    val_proba = pipe.predict_proba(X_val)[:, 1]
    capacity_500 = float(np.sort(val_proba)[-500])
    calib = evaluate.calibration_decision(val_proba, val[TARGET].to_numpy())
    curves = {"uncalibrated": evaluate.reliability(calib["check_proba"], calib["check_y"])}
    if calib["use_calibration"]:
        curves["isotonic, out of sample"] = evaluate.reliability(
            calib["isotonic_check"].predict(calib["check_proba"]), calib["check_y"]
        )
    plot_reliability(curves, FIG / "reliability_diagram.png")
    print(f"Brier on the held-out half of validation: uncalibrated "
          f"{calib['brier_uncalibrated']:.4f} | isotonic {calib['brier_isotonic']:.4f} | "
          f"gain {calib['brier_gain_out_of_sample']:.4f} | use calibration: "
          f"{calib['use_calibration']} (isotonic fitted on {calib['fit_rows']} rows, "
          f"scored on the other {calib['check_rows']})")

    print("\n=== capacity view on the validation set ===")
    capacity = capacity_analysis(val, val_proba, threshold)
    capacity.to_csv(OUT / "capacity_analysis.csv", index=False)
    print(capacity.round(3).to_string(index=False))

    print("\n=== segment error analysis on the validation set ===")
    val_frame = val.copy()
    val_frame["tenure_band"] = pd.cut(
        val_frame["tenure_months"], bins=[0, 12, 24, 48, 72],
        labels=["1-12", "13-24", "25-48", "49-72"],
    )
    segments = pd.concat(
        [
            evaluate.segment_analysis(val_frame, val_proba, capacity_500, "region"),
            evaluate.segment_analysis(val_frame, val_proba, capacity_500, "contract"),
            evaluate.segment_analysis(val_frame, val_proba, capacity_500, "tenure_band"),
            evaluate.segment_analysis(val_frame, val_proba, capacity_500, "plan_type"),
        ],
        ignore_index=True,
    )
    segments.to_csv(OUT / "segment_errors.csv", index=False)
    print(segments.round(3).to_string(index=False))

    print("\n=== the test set, opened once ===")
    X_test = test.drop(columns=[TARGET, ID, GROUP])
    test_proba = pipe.predict_proba(X_test)[:, 1]
    if calib["use_calibration"]:
        test_proba = calib["isotonic"].predict(test_proba)

    policies = {"cost_optimal": threshold, "capacity_500": capacity_500}
    (OUT / "policies.json").write_text(json.dumps(policies, indent=2) + "\n")

    y_test = test[TARGET].to_numpy()
    metrics = evaluate.test_metrics(y_test, test_proba, threshold)
    refs_test = evaluate.reference_costs(y_test)
    cost_at_best = evaluate.expected_cost(y_test, test_proba, threshold)
    cost_at_half = evaluate.expected_cost(y_test, test_proba, 0.5)
    (OUT / "test_reference_costs.json").write_text(
        json.dumps(
            {"reference_costs_test": refs_test, "policy_cost_at_threshold": cost_at_best,
             "policy_cost_at_0_50": cost_at_half,
             "note": "every reference and every policy cost below is computed on the test set, "
                     "the same rows the policy is scored on"},
            indent=2) + "\n")
    print(f"\nreference costs on the test set: {refs_test}")
    print(f"policy cost at threshold {threshold:.2f}: {cost_at_best['cost_egp']:.0f} EGP "
          f"({cost_at_best['cost_per_customer']:.2f} per customer)")
    print(f"policy cost at threshold 0.50: {cost_at_half['cost_egp']:.0f} EGP "
          f"({cost_at_half['cost_per_customer']:.2f} per customer)")
    print(f"saving against call-nobody: "
          f"{refs_test['call_nobody_egp'] - cost_at_best['cost_egp']:.0f} EGP | against "
          f"call-everyone: {refs_test['call_everyone_egp'] - cost_at_best['cost_egp']:.0f} EGP")
    metrics.update(
        {"threshold": threshold, "selected_model": selected,
         "reference_cost_call_nobody_egp": refs_test["call_nobody_egp"],
         "reference_cost_call_everyone_egp": refs_test["call_everyone_egp"],
         "cost_at_threshold_0_50_egp": cost_at_half["cost_egp"],
         "cost_at_threshold_0_50_per_customer": cost_at_half["cost_per_customer"],
         "trees_from_early_stopping": best_iter,
         "cv_pr_auc_search_lightgbm": lgb_cv, "cv_pr_auc_search_random_forest": rf_cv,
         "calibration_used": calib["use_calibration"],
         "capacity_500_cutoff": capacity_500}
    )
    (OUT / "test_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))

    print("\n=== fairness by age group, on the test set, for both policies ===")
    fair_parts, gap_rows = [], []
    for name, cut in policies.items():
        fair, gaps = evaluate.fairness_table(test, test_proba, cut)
        fair.insert(0, "policy", name)
        fair["threshold_used"] = cut
        fair_parts.append(fair)
        gap_rows.append({"policy": name, "threshold": cut, **gaps})
    fairness = pd.concat(fair_parts, ignore_index=True)
    fairness.to_csv(OUT / "fairness_by_age.csv", index=False)
    (OUT / "fairness_gaps.json").write_text(json.dumps(gap_rows, indent=2) + "\n")
    print(fairness.round(3).to_string(index=False))
    print(json.dumps(gap_rows, indent=2))

    print("\n=== explanations ===")
    perm = evaluate.permutation_table(pipe, X_test, y_test)
    perm.to_csv(OUT / "permutation_importance.csv", index=False)
    print(perm.round(4).to_string(index=False))
    plot_permutation(perm, FIG / "permutation_importance.png")

    print("\n=== SHAP contributions in log-odds, from the boosted model ===")
    prep_lgb = lgb_pipe.named_steps["prep"]
    feature_names = list(prep_lgb.get_feature_names_out())
    X_lgb = prep_lgb.transform(X_test)
    if hasattr(X_lgb, "toarray"):
        X_lgb = X_lgb.toarray()
    X_lgb = np.asarray(X_lgb, dtype=float)
    booster = lgb_pipe.named_steps["model"].booster_
    contrib = np.asarray(booster.predict(X_lgb, pred_contrib=True))
    shap_values = contrib[:, :-1]
    base = float(contrib[0, -1])
    raw_margin = np.asarray(booster.predict(X_lgb, raw_score=True))
    shap_plots.summary(shap_values, X_lgb, feature_names, FIG)

    order = np.argsort(-test_proba)
    picked = []
    written = []
    for idx in order:
        group = test.iloc[idx][GROUP]
        if group in picked:
            continue
        picked.append(group)
        shap_plots.waterfall(shap_values[idx], feature_names, base,
                             FIG / f"shap_waterfall_{test.iloc[idx][ID]}.png")
        written.append(f"shap_waterfall_{test.iloc[idx][ID]}.png")
        if len(picked) == 3:
            break
    additivity = float(np.max(np.abs(shap_values.sum(axis=1) + base - raw_margin)))
    (OUT / "shap_units.json").write_text(
        json.dumps(
            {"units": "log-odds, the boosted model's raw margin",
             "explained_model": "lightgbm_tuned",
             "scored_model": selected,
             "max_abs_gap_in_log_odds": additivity,
             "n_rows_checked": int(len(raw_margin)),
             "base_value_log_odds": base,
             "note": "the forest has no additive margin, so the effects of the scored model "
                     "are reported as permutation importance on the test set instead"},
            indent=2) + "\n")
    print(f"waterfall plots written: {written}")
    print(f"SHAP additivity: the largest gap between the SHAP sum plus the base value and the "
          f"raw margin is {additivity:.2e} log-odds over {len(raw_margin)} test rows")

    print("\n=== the retention call lists ===")
    for name, cut in policies.items():
        call = test[[ID, GROUP, "plan_type", "contract", "tenure_months",
                     "monthly_charges"]].copy()
        call["churn_probability"] = test_proba
        call["actual_churn"] = test[TARGET].to_numpy()
        call = call[call["churn_probability"] >= cut].sort_values(
            "churn_probability", ascending=False
        )
        suffix = "" if name == "cost_optimal" else "_capacity_500"
        call.to_csv(OUT / f"retention_call_list{suffix}.csv", index=False)
        tp = int(call["actual_churn"].sum())
        print(f"{name} (cutoff {cut:.3f}): {len(call)} of {len(test)} customers, "
              f"precision {tp / max(len(call), 1):.3f}, "
              f"recall {tp / max(int(test[TARGET].sum()), 1):.3f}")

    fn = test[[ID, GROUP, "plan_type", "contract", "tenure_months", "monthly_charges",
               "support_calls_90d", "late_payments_6m"]].copy()
    fn["churn_probability"] = test_proba
    fn = fn[(test[TARGET].to_numpy() == 1) & (test_proba < capacity_500)].sort_values(
        "churn_probability", ascending=False
    )
    fn.to_csv(OUT / "false_negatives.csv", index=False)
    print(f"false negatives at the capacity policy written: {len(fn)}")
    print(f"figures in {FIG}")
    report_evidence.write(df, train, val, test, calib, {
        "selected": selected, "top_model": str(top_name), "top_cv_pr_auc": top_score,
        "forest_cv_pr_auc": rf_score, "paired_noise_band": noise_band,
        "selected_cv_pr_auc": float(tuned.loc[tuned["model"] == selected, "cv_pr_auc"].iloc[0]),
    })
    report_numbers.render_files()


if __name__ == "__main__":
    main()
