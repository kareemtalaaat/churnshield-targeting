"""Explain the frozen model. Run after src.run_all: python -m src.explain The forest that produced the call list is refitted with the recorded search parameters and seed, then SHAP values are computed for that model in predicted-probability space, with the additivity check printed."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src import data, models, report_numbers, shap_plots
from src.config import FIG, OUT, ROOT, SEED
from src.data import GROUP, ID, TARGET


def frozen_forest(train) -> Pipeline:
    """The selected forest, rebuilt from the parameters the search wrote to outputs."""
    tuned = pd.read_csv(OUT / "tuned_candidates.csv")
    params = json.loads(tuned.loc[tuned["model"] == "random_forest_tuned", "params"].iloc[0])
    pipe = Pipeline(
        [("prep", models.preprocessor()),
         ("model", RandomForestClassifier(random_state=SEED, n_jobs=2, **params))]
    )
    features = train.drop(columns=[TARGET, ID, GROUP])
    pipe.fit(features, train[TARGET])
    return pipe


def main() -> None:
    FIG.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    df = data.load()
    train, val, test = data.split(df)
    pipe = frozen_forest(train)

    prep = pipe.named_steps["prep"]
    forest = pipe.named_steps["model"]
    names = list(prep.get_feature_names_out())
    X_test = np.asarray(prep.transform(test.drop(columns=[TARGET, ID, GROUP])), dtype=float)
    probability = forest.predict_proba(X_test)[:, 1]

    explainer = shap.TreeExplainer(forest)
    values = explainer.shap_values(X_test)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values, dtype=float)
    if values.ndim == 3:
        values = values[:, :, -1]
    base = explainer.expected_value
    base = float(np.ravel(np.asarray(base, dtype=float))[-1])

    print("=== SHAP contributions in predicted probability, from the frozen random forest ===")
    shap_plots.summary(values, X_test, names, FIG, "Random forest", "predicted probability")

    call_list = pd.read_csv(OUT / "retention_call_list.csv")
    picked, written = [], []
    for customer in call_list[ID]:
        row = test.index[test[ID] == customer]
        if not len(row):
            continue
        idx = int(row[0])
        group = test.iloc[idx][GROUP]
        if group in picked:
            continue
        picked.append(group)
        path = FIG / f"shap_waterfall_{customer}.png"
        shap_plots.waterfall(values[idx], names, base, path, "Random forest", "predicted probability")
        written.append(path.name)
        if len(picked) == 3:
            break

    gap = float(np.max(np.abs(values.sum(axis=1) + base - probability)))
    noise_column = [i for i, name in enumerate(names) if "random_noise" in name][0]
    noise_shap = float(np.abs(values[:, noise_column]).mean())
    (OUT / "shap_units.json").write_text(
        json.dumps(
            {"units": "predicted churn probability",
             "explained_model": "random_forest_tuned",
             "scored_model": "random_forest_tuned",
             "max_abs_gap_in_probability": gap,
             "n_rows_checked": int(len(probability)),
             "base_value_probability": base,
             "random_noise_mean_abs_shap": noise_shap,
             "note": "a forest has no additive log-odds margin, so the contributions are in "
                     "probability space: the base value plus the contributions equals the "
                     "predicted probability of the frozen model"},
            indent=2) + "\n")
    print(f"waterfall plots written: {written}")
    print(f"SHAP additivity: the largest gap between the SHAP sum plus the base value and the "
          f"predicted probability is {gap:.2e} over {len(probability)} test rows")
    print(f"figures in {FIG}")
    print(f"evidence in {OUT}")
    report_numbers.render_files()


if __name__ == "__main__":
    main()
