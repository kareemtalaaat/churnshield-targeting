"""Candidate models, the imbalance experiment, the two small searches, and the paired fold check.

Every model is a pipeline. The only fitted preprocessing is the scaler in the linear pipeline; the
encoding itself is a fixed mapping from `src/features.py`, so nothing is learned from the held-out
rows. All candidates are scored on the same stratified folds of the training set.
"""

from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import COST_FN, COST_FP, N_FOLDS, SEED
from src.features import FEATURES

COST_RATIO = COST_FN / COST_FP

LIGHTGBM_SPACE = {
    "model__n_estimators": [300, 500, 800],
    "model__num_leaves": [7, 15, 31],
    "model__learning_rate": [0.02, 0.04, 0.08],
    "model__min_child_samples": [15, 25, 50],
    "model__subsample": [0.7, 0.85, 1.0],
    "model__colsample_bytree": [0.6, 0.8, 1.0],
    "model__reg_lambda": [0.0, 1.0, 5.0],
}

LOGISTIC_SPACE = {
    "model__C": [0.03, 0.1, 0.3, 1.0, 3.0],
    "model__l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0],
}


def make_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)


def logistic_pipeline(**params) -> Pipeline:
    defaults = dict(max_iter=5000, solver="saga", penalty="elasticnet", l1_ratio=0.3, C=0.5)
    defaults.update(params)
    return Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(random_state=SEED, **defaults))])


def family(name: str, treatment: str = "none"):
    """One candidate, with the imbalance treatment applied inside the pipeline."""
    sampler = None
    if treatment == "undersample":
        sampler = RandomUnderSampler(sampling_strategy=0.5, random_state=SEED)
    elif treatment == "oversample":
        sampler = RandomOverSampler(sampling_strategy=0.5, random_state=SEED)
    weighted = treatment == "class_weight"

    if name == "baseline_stratified":
        return Pipeline([("model", DummyClassifier(strategy="stratified", random_state=SEED))])
    if name == "logistic_elasticnet":
        pipe = logistic_pipeline(class_weight="balanced" if weighted else None)
    elif name == "extra_trees":
        pipe = Pipeline([("model", ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=3, max_features=0.5,
            class_weight="balanced" if weighted else None, random_state=SEED, n_jobs=2))])
    elif name == "random_forest":
        pipe = Pipeline([("model", RandomForestClassifier(
            n_estimators=300, min_samples_leaf=6, max_features="sqrt",
            class_weight="balanced" if weighted else None, random_state=SEED, n_jobs=2))])
    elif name == "lightgbm":
        pipe = Pipeline([("model", lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.04, num_leaves=15, min_child_samples=25,
            subsample=0.85, colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED,
            verbose=-1, n_jobs=2, scale_pos_weight=COST_RATIO if weighted else 1.0))])
    else:
        raise ValueError(f"unknown model {name}")
    if sampler is None:
        return pipe
    return ImbPipeline([("sample", sampler)] + list(pipe.steps))


def cross_validate_candidate(name: str, treatment: str, train: pd.DataFrame) -> dict:
    """Mean and spread of PR-AUC and ROC-AUC on identical folds, plus the out-of-fold probabilities."""
    X, y = train[FEATURES], train["churn"]
    cv = make_cv()
    pr, roc, fit_times, oof = [], [], [], np.zeros(len(y))
    for fit_rows, score_rows in cv.split(X, y):
        started = time.perf_counter()
        fitted = clone(family(name, treatment)).fit(X.iloc[fit_rows], y.iloc[fit_rows])
        fit_times.append(time.perf_counter() - started)
        proba = fitted.predict_proba(X.iloc[score_rows])[:, 1]
        oof[score_rows] = proba
        pr.append(average_precision_score(y.iloc[score_rows], proba))
        roc.append(roc_auc_score(y.iloc[score_rows], proba))
    row = {
        "model": name,
        "treatment": treatment,
        "pr_auc_mean": float(np.mean(pr)),
        "pr_auc_std": float(np.std(pr)),
        "roc_auc_mean": float(np.mean(roc)),
        "roc_auc_std": float(np.std(roc)),
        "fit_seconds": float(np.mean(fit_times)),
        # Rounded so the table reproduces exactly: the last digits of a float mean move with thread
        # scheduling, and this table is compared between runs.
        "mean_oof_probability": round(float(oof.mean()), 10),
        "fold_pr_auc": json.dumps([round(float(value), 6) for value in pr]),
    }
    print(f"{name:18s} {treatment:12s} PR-AUC {row['pr_auc_mean']:.4f} +/- {row['pr_auc_std']:.4f} | "
          f"ROC-AUC {row['roc_auc_mean']:.4f} | mean out-of-fold probability "
          f"{row['mean_oof_probability']:.3f} | {row['fit_seconds']:.1f}s")
    return row


def compare_families(train: pd.DataFrame) -> list[dict]:
    """Every family under the plain treatment, so the brief's four-way comparison is on the page."""
    return [cross_validate_candidate(name, "none", train)
            for name in ("baseline_stratified", "logistic_elasticnet", "random_forest",
                         "extra_trees", "lightgbm")]


def imbalance_experiment(train: pd.DataFrame) -> list[dict]:
    """The same folds, three ways of handling a 25% positive class."""
    rows = []
    for name in ("logistic_elasticnet", "lightgbm"):
        for treatment in ("none", "class_weight", "undersample", "oversample"):
            rows.append(cross_validate_candidate(name, treatment, train))
    return rows


def choose_treatment(rows: list[dict]) -> pd.DataFrame:
    """Per family, the treatment with the best mean CV PR-AUC, with the plain run beside it."""
    table = pd.DataFrame(rows)
    out = []
    for name, block in table.groupby("model"):
        best = block.loc[block["pr_auc_mean"].idxmax()]
        plain = block[block["treatment"] == "none"].iloc[0]
        out.append({
            "model": name,
            "best_treatment": best["treatment"],
            "best_pr_auc": float(best["pr_auc_mean"]),
            "plain_pr_auc": float(plain["pr_auc_mean"]),
            "gain_over_plain": float(best["pr_auc_mean"] - plain["pr_auc_mean"]),
            "within_one_fold_sd": bool(abs(best["pr_auc_mean"] - plain["pr_auc_mean"])
                                       < plain["pr_auc_std"]),
        })
    return pd.DataFrame(out)


def tune(name: str, train: pd.DataFrame, treatment: str, n_iter: int) -> tuple[dict, float, Pipeline]:
    """Randomized search on the training folds only, scored by average precision."""
    X, y = train[FEATURES], train["churn"]
    space = LIGHTGBM_SPACE if name == "lightgbm" else LOGISTIC_SPACE
    search = RandomizedSearchCV(
        family(name, treatment), space, n_iter=n_iter, scoring="average_precision",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
        random_state=SEED, n_jobs=1, refit=True,
    )
    search.fit(X, y)
    best = {key.replace("model__", ""): value for key, value in search.best_params_.items()}
    print(f"tuned {name}: {best} | CV PR-AUC {search.best_score_:.4f}")
    return best, float(search.best_score_), search.best_estimator_


def early_stopped_lightgbm(train: pd.DataFrame, val: pd.DataFrame, params: dict):
    """Tree count chosen on the validation rows, never on the test rows."""
    X_tr, y_tr = train[FEATURES], train["churn"]
    X_val, y_val = val[FEATURES], val["churn"]
    model = lgb.LGBMClassifier(
        n_estimators=3000, learning_rate=params.get("learning_rate", 0.04),
        num_leaves=params.get("num_leaves", 15), min_child_samples=params.get("min_child_samples", 25),
        subsample=params.get("subsample", 0.85), colsample_bytree=params.get("colsample_bytree", 0.8),
        reg_lambda=params.get("reg_lambda", 1.0), random_state=SEED, verbose=-1, n_jobs=2,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(80, verbose=False)])
    trees = int(model.best_iteration_ or model.n_estimators)
    print(f"early stopping picked {trees} trees on the validation rows")
    return model, trees


def paired_comparison(rows: list[dict], names: list[str]) -> pd.DataFrame:
    """Fold-by-fold PR-AUC differences, so a ranking inside the fold noise can be recognised."""
    by_name = {row["model"]: np.array(json.loads(row["fold_pr_auc"]), dtype=float) for row in rows}
    out = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = by_name[names[i]], by_name[names[j]]
            diff = a - b
            out.append({
                "model_a": names[i], "model_b": names[j],
                "mean_pr_auc_a": float(a.mean()), "mean_pr_auc_b": float(b.mean()),
                "mean_fold_difference": float(diff.mean()),
                "sd_fold_difference": float(diff.std(ddof=1)) if len(diff) > 1 else 0.0,
                "folds_favouring_a": int((diff > 0).sum()),
                "folds": len(diff),
                "inside_fold_noise": bool(abs(diff.mean()) < (diff.std(ddof=1) if len(diff) > 1 else 0.0)),
            })
    return pd.DataFrame(out)


def choose_winner(difference: float, spread: float) -> tuple[str, str]:
    """Pick the frozen model from a paired difference and the spread of the paired fold differences.

    The rule the round-8 review asked for: a gap smaller than the spread of the two candidates'
    fold-by-fold differences is not a ranking, and the simpler model takes the tie. It is a function
    rather than three lines inside the pipeline so the rule can be tested on its own, which is what
    tests/test_contracts.py does with a synthetic clear lead and a synthetic tie.
    """
    if abs(difference) <= spread:
        return "logistic_elasticnet", (
            f"the two tuned candidates are {abs(difference):.4f} PR-AUC apart, inside the "
            f"{spread:.4f} standard deviation of their paired fold-by-fold differences, so the "
            f"simpler model wins the tie")
    winner = "lightgbm" if difference > 0 else "logistic_elasticnet"
    return winner, (
        f"{winner} leads the other tuned candidate by {abs(difference):.4f} PR-AUC, wider than the "
        f"{spread:.4f} standard deviation of their paired fold-by-fold differences")


def cross_validate_tuned(name: str, treatment: str, params: dict, train: pd.DataFrame) -> dict:
    """The same folds again, with the tuned parameters, so the winner is judged on identical rows."""
    pipe = family(name, treatment)
    pipe.set_params(**{f"model__{key}": value for key, value in params.items()})
    X, y = train[FEATURES], train["churn"]
    cv = make_cv()
    pr, roc = [], []
    for fit_rows, score_rows in cv.split(X, y):
        fitted = clone(pipe).fit(X.iloc[fit_rows], y.iloc[fit_rows])
        proba = fitted.predict_proba(X.iloc[score_rows])[:, 1]
        pr.append(average_precision_score(y.iloc[score_rows], proba))
        roc.append(roc_auc_score(y.iloc[score_rows], proba))
    row = {"model": f"{name}_tuned", "treatment": treatment,
           "pr_auc_mean": float(np.mean(pr)), "pr_auc_std": float(np.std(pr)),
           "roc_auc_mean": float(np.mean(roc)), "roc_auc_std": float(np.std(roc)),
           "fold_pr_auc": json.dumps([round(float(value), 6) for value in pr])}
    print(f"{row['model']:26s} PR-AUC {row['pr_auc_mean']:.4f} +/- {row['pr_auc_std']:.4f}")
    return row


def search_space_dump() -> dict:
    return {
        "lightgbm": {key.replace("model__", ""): value for key, value in LIGHTGBM_SPACE.items()},
        "logistic_elasticnet": {key.replace("model__", ""): value for key, value in LOGISTIC_SPACE.items()},
        "lightgbm_n_iter": 20,
        "logistic_n_iter": 10,
        "scoring": "average_precision",
        "cv": f"StratifiedKFold(n_splits={N_FOLDS}, shuffle=True, random_state={SEED})",
        "cost_ratio_used_for_class_weights": COST_RATIO,
    }
