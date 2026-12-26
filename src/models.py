"""Candidate models, all preprocessing inside the pipeline, compared on the same folds."""

from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import N_FOLDS, SEED
from src.data import CATEGORICAL, NUMERIC


def preprocessor() -> ColumnTransformer:
    """Scaling and one-hot encoding fitted inside each fold, never outside."""
    numeric = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)]
    )


def make_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)


def candidates(imbalance: bool = False) -> dict[str, Pipeline]:
    """The four candidates. imbalance=True adds class weights to the two that take them."""
    cw = "balanced" if imbalance else None
    return {
        "baseline_prior": Pipeline(
            [("prep", preprocessor()), ("model", DummyClassifier(strategy="prior"))]
        ),
        "logistic": Pipeline(
            [
                ("prep", preprocessor()),
                ("model", LogisticRegression(max_iter=2000, class_weight=cw, random_state=SEED)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("prep", preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300, min_samples_leaf=5, class_weight=cw,
                        random_state=SEED, n_jobs=2,
                    ),
                ),
            ]
        ),
        "lightgbm": Pipeline(
            [
                ("prep", preprocessor()),
                (
                    "model",
                    lgb.LGBMClassifier(
                        n_estimators=400, learning_rate=0.05, num_leaves=31,
                        subsample=0.9, colsample_bytree=0.9, random_state=SEED,
                        verbose=-1, n_jobs=2,
                        scale_pos_weight=(1 if not imbalance else 3.0),
                    ),
                ),
            ]
        ),
    }


def compare(train, imbalance: bool = False) -> list[dict]:
    """Mean and spread of PR-AUC and ROC-AUC on identical stratified folds, plus the mean out-of-fold probability."""
    cv = make_cv()
    X, y = train.drop(columns=["churn", "customer_id", "age_group"]), train["churn"]
    rows = []
    for name, pipe in candidates(imbalance).items():
        pr, roc, fit_times, oof = [], [], [], np.zeros(len(y))
        for fit_rows, score_rows in cv.split(X, y):
            started = time.perf_counter()
            fitted = clone(pipe).fit(X.iloc[fit_rows], y.iloc[fit_rows])
            fit_times.append(time.perf_counter() - started)
            proba = fitted.predict_proba(X.iloc[score_rows])[:, 1]
            oof[score_rows] = proba
            pr.append(average_precision_score(y.iloc[score_rows], proba))
            roc.append(roc_auc_score(y.iloc[score_rows], proba))
        rows.append(
            {
                "model": name,
                "imbalance": "class_weight" if imbalance else "plain",
                "pr_auc_mean": float(np.mean(pr)),
                "pr_auc_std": float(np.std(pr)),
                "roc_auc_mean": float(np.mean(roc)),
                "roc_auc_std": float(np.std(roc)),
                "fit_seconds": float(np.mean(fit_times)),
                "mean_oof_probability": float(oof.mean()),
                "fold_pr_auc": json.dumps([float(value) for value in pr]),
            }
        )
        print(f"{name:15s} PR-AUC {np.mean(pr):.4f} +/- {np.std(pr):.4f} | "
              f"ROC-AUC {np.mean(roc):.4f} +/- {np.std(roc):.4f} | "
              f"mean out-of-fold probability {oof.mean():.3f} | {np.mean(fit_times):.1f}s")
    return rows


LIGHTGBM_SPACE = {
    "model__n_estimators": [200, 300, 400, 600],
    "model__num_leaves": [15, 31, 63],
    "model__learning_rate": [0.02, 0.05, 0.1],
    "model__min_child_samples": [10, 20, 40],
    "model__subsample": [0.7, 0.9, 1.0],
    "model__colsample_bytree": [0.7, 0.9, 1.0],
}

RANDOM_FOREST_SPACE = {
    "model__n_estimators": [200, 300],
    "model__max_depth": [None, 6, 10, 16],
    "model__min_samples_leaf": [1, 5, 10, 20],
    "model__max_features": ["sqrt", 0.5, 1.0],
}


def search_spaces() -> dict:
    """The exact grids the two searches draw from, so the report can print them."""
    return {"lightgbm": LIGHTGBM_SPACE, "random_forest": RANDOM_FOREST_SPACE,
            "lightgbm_n_iter": 15, "random_forest_n_iter": 6,
            "scoring": "average_precision",
            "cv": f"StratifiedKFold({N_FOLDS}, shuffle=True, seed {SEED})"}


def tune_lightgbm(train) -> tuple[dict, float]:
    """Randomized search on the training set only."""
    X, y = train.drop(columns=["churn", "customer_id", "age_group"]), train["churn"]
    pipe = candidates()["lightgbm"]
    space = LIGHTGBM_SPACE
    search = RandomizedSearchCV(
        pipe, space, n_iter=15, scoring="average_precision", cv=make_cv(),
        random_state=SEED, n_jobs=1, refit=False,
    )
    search.fit(X, y)
    best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    print(f"best lightgbm params {best} | CV PR-AUC {search.best_score_:.4f}")
    return best, float(search.best_score_)


def fit_with_early_stopping(train, val, params: dict):
    """Choose the number of trees on the validation set, never on test."""
    X_tr = train.drop(columns=["churn", "customer_id", "age_group"])
    y_tr = train["churn"]
    X_val = val.drop(columns=["churn", "customer_id", "age_group"])
    y_val = val["churn"]
    pipe = Pipeline(
        [
            ("prep", preprocessor()),
            (
                "model",
                lgb.LGBMClassifier(
                    n_estimators=2000, learning_rate=params.get("learning_rate", 0.05),
                    num_leaves=params.get("num_leaves", 31),
                    min_child_samples=params.get("min_child_samples", 20),
                    subsample=params.get("subsample", 0.9),
                    colsample_bytree=params.get("colsample_bytree", 0.9),
                    random_state=SEED, verbose=-1, n_jobs=2,
                ),
            ),
        ]
    )
    prep = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]
    train_features = prep.fit_transform(X_tr)
    val_features = prep.transform(X_val)
    model.fit(train_features, y_tr, eval_set=[(val_features, y_val)],
              eval_metric="average_precision", callbacks=[lgb.early_stopping(50, verbose=False)])
    best_iter = int(pipe.named_steps["model"].best_iteration_ or pipe.named_steps["model"].n_estimators)
    print(f"early stopping picked {best_iter} trees on the validation set")
    return pipe, best_iter


def paired_comparison(rows: list[dict], top: list[str]) -> pd.DataFrame:
    """Fold-by-fold PR-AUC differences between candidates, to judge noise."""
    by_model = {r["model"]: np.array(json.loads(r["fold_pr_auc"]), dtype=float) for r in rows}
    out = []
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            a, b = by_model[top[i]], by_model[top[j]]
            diff = a - b
            out.append(
                {
                    "model_a": top[i], "model_b": top[j],
                    "mean_pr_auc_a": float(a.mean()), "mean_pr_auc_b": float(b.mean()),
                    "mean_fold_difference": float(diff.mean()),
                    "std_fold_difference": float(diff.std(ddof=1)),
                    "min_fold_difference": float(diff.min()),
                    "max_fold_difference": float(diff.max()),
                    "all_folds_favour_a": bool((diff > 0).all()),
                    "looks_like_noise": bool(abs(diff.mean()) < diff.std(ddof=1)),
                }
            )
    return pd.DataFrame(out)


def tune_random_forest(train, n_iter: int = 6):
    """Randomized search for the random forest on the training set only."""
    X, y = train.drop(columns=["churn", "customer_id", "age_group"]), train["churn"]
    pipe = candidates()["random_forest"]
    space = RANDOM_FOREST_SPACE
    search = RandomizedSearchCV(
        pipe, space, n_iter=n_iter, scoring="average_precision", cv=make_cv(),
        random_state=SEED, n_jobs=1, refit=True,
    )
    search.fit(X, y)
    best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    print(f"best random forest params {best} | CV PR-AUC {search.best_score_:.4f}")
    return best, float(search.best_score_), search.best_estimator_
