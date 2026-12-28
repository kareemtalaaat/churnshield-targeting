"""Permutation importance and SHAP for the frozen model: python -m src.explain

Both are computed on the test rows, after the model and the rule are frozen, so nothing here can
change the model. The SHAP values are checked against the model's own margin before they are
plotted: an explanation that does not add up is not an explanation.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from src.config import FIG, OUT, SEED
from src.features import FEATURES, TARGET

BLUE, ORANGE = "#1f5c8b", "#c8622a"


def permutation_table(pipe, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    result = permutation_importance(pipe, X, y, scoring="average_precision", n_repeats=5,
                                    random_state=SEED, n_jobs=1)
    return (pd.DataFrame({"feature": X.columns,
                          "importance_mean": result.importances_mean,
                          "importance_std": result.importances_std})
            .sort_values("importance_mean", ascending=False).reset_index(drop=True))


def plot_permutation(table: pd.DataFrame) -> None:
    ordered = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(ordered["feature"], ordered["importance_mean"], xerr=ordered["importance_std"],
            color=BLUE)
    ax.set_xlabel("drop in test PR-AUC when the column is shuffled")
    ax.set_title("Permutation importance on the test rows, five repeats")
    fig.tight_layout()
    fig.savefig(FIG / "permutation_pr_auc.png")
    plt.close(fig)


def shap_values(pipe, sample: pd.DataFrame):
    """Tree SHAP for tree models, linear SHAP for the logistic pipeline, on the matrix each one sees."""
    model = pipe.named_steps["model"] if "model" in pipe.named_steps else pipe[-1]
    if "scale" in pipe.named_steps:
        matrix = pipe.named_steps["scale"].transform(sample)
        explainer = shap.LinearExplainer(model, shap.maskers.Independent(matrix, max_samples=len(matrix)))
        values = explainer.shap_values(matrix)
        raw = model.decision_function(matrix)
    else:
        matrix = sample.to_numpy()
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(matrix)
        if isinstance(values, list):
            values = values[1]
        raw = model.predict(matrix, raw_score=True)
    return explainer, np.asarray(values), np.asarray(raw), matrix


def plot_beeswarm(values: np.ndarray, X: pd.DataFrame) -> None:
    shap.summary_plot(values, X, show=False, max_display=12)
    fig = plt.gcf()
    fig.set_size_inches(7.5, 5)
    fig.axes[0].set_title("SHAP: how each column moves the churn score")
    fig.tight_layout()
    fig.savefig(FIG / "shap_beeswarm.png", bbox_inches="tight")
    plt.close(fig)


def plot_bar(summary: pd.DataFrame) -> None:
    ordered = summary.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(ordered["feature"], ordered["mean_abs_shap"], color=ORANGE)
    ax.set_xlabel("mean absolute SHAP value (log-odds)")
    ax.set_title("SHAP bar: average size of each column's contribution")
    fig.tight_layout()
    fig.savefig(FIG / "shap_bar.png")
    plt.close(fig)


def plot_waterfall(explanation, index: int, title: str, path) -> None:
    shap.plots.waterfall(explanation[index], max_display=10, show=False)
    fig = plt.gcf()
    fig.set_size_inches(7.5, 4.8)
    fig.axes[0].set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def run(pipe, test: pd.DataFrame, proba: np.ndarray, threshold: float | None = None) -> dict:
    X = test[FEATURES]
    y = test[TARGET].to_numpy()

    table = permutation_table(pipe, X, y)
    table.to_csv(OUT / "permutation_importance.csv", index=False)
    print(table.head(8).to_string(index=False))
    plot_permutation(table)

    sample = X.sample(n=min(1200, len(X)), random_state=SEED)
    explainer, values, raw_margin, matrix = shap_values(pipe, sample)

    rebuilt = values.sum(axis=1) + float(np.ravel(explainer.expected_value)[0])
    gap = float(np.max(np.abs(rebuilt - raw_margin)))
    check = {"rows_explained": int(len(sample)), "max_abs_additivity_gap": gap,
             "tolerance": 1e-6, "passed": bool(gap < 1e-6)}
    (OUT / "shap_check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    print(f"SHAP additivity check: {check}")

    summary = (pd.DataFrame({"feature": sample.columns,
                             "mean_abs_shap": np.abs(values).mean(axis=0)})
               .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
    summary.to_csv(OUT / "shap_summary.csv", index=False)
    plot_beeswarm(values, sample)
    plot_bar(summary)

    explanation = shap.Explanation(values=values, base_values=np.ravel(explainer.expected_value)[0],
                                   data=np.asarray(matrix), feature_names=list(sample.columns))
    sample_positions = {index: position for position, index in enumerate(sample.index)}
    # Three customers the operating rule actually flags, at three different score levels, so the
    # waterfalls explain the list the retention team is given rather than arbitrary rows.
    cut = float(threshold) if threshold is not None else 0.5
    ranked = [index for index in np.argsort(-proba) if X.index[index] in sample_positions]
    flagged = [index for index in ranked if proba[index] >= cut]
    if len(flagged) < 3:
        flagged = ranked[:3]
    positions = [0, len(flagged) // 2, len(flagged) - 1]
    titles = ["Highest-scoring customer on the call list",
              "A customer near the middle of the call list",
              "The lowest-scoring customer still on the call list"]
    files = ["shap_waterfall_highest_risk.png", "shap_waterfall_middle_risk.png",
             "shap_waterfall_threshold_edge.png"]
    rows = []
    for position, title, filename in zip(positions, titles, files):
        index = flagged[position]
        plot_waterfall(explanation, sample_positions[X.index[index]], title, FIG / filename)
        rows.append({"customer_id": int(X.index[index]), "churn_probability": float(proba[index]),
                     "actual_churn": int(y[index]), "flagged": bool(proba[index] >= cut),
                     "figure": filename, "what_it_shows": title})
    (OUT / "shap_waterfall_customers.csv").write_text(
        pd.DataFrame(rows).to_csv(index=False), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))
    return {"additivity_check": check, "top_features": summary.head(5)["feature"].tolist(),
            "waterfall_customers": rows}


if __name__ == "__main__":
    raise SystemExit("run this through src.run_all, which freezes the model first")

def compare_with_tree(pipe_winner, pipe_tree, test: pd.DataFrame) -> pd.DataFrame:
    """Explain both the chosen model and the tuned boosted model on the same rows."""
    X = test[FEATURES]
    y = test[TARGET].to_numpy()
    sample = X.sample(n=min(1200, len(X)), random_state=SEED)
    rows = []
    for label, pipe in (("chosen_model", pipe_winner), ("tuned_lightgbm", pipe_tree)):
        perm = permutation_table(pipe, X, y).set_index("feature")["importance_mean"]
        _, values, _, _ = shap_values(pipe, sample)
        shap_mean = pd.Series(np.abs(values).mean(axis=0), index=sample.columns)
        for feature in sample.columns:
            rows.append({"model": label, "feature": feature,
                         "permutation_pr_auc_drop": float(perm.get(feature, np.nan)),
                         "mean_abs_shap": float(shap_mean.get(feature, np.nan))})
    table = (pd.DataFrame(rows)
             .sort_values(["model", "mean_abs_shap"], ascending=[True, False])
             .reset_index(drop=True))
    table.to_csv(OUT / "explanation_comparison.csv", index=False)
    top = {label: list(part.head(3)["feature"]) for label, part in table.groupby("model")}
    (OUT / "explanation_comparison_top.json").write_text(
        json.dumps(top, indent=2), encoding="utf-8")
    print("top features by mean |SHAP|: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in top.items()))
    return table
