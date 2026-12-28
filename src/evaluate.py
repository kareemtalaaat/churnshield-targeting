"""Cost arithmetic, the threshold decision, calibration, lift, fairness and segment errors.

The threshold is chosen from out-of-fold probabilities on the training rows only. The test rows are
scored once, after the model and the rule are frozen.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_score, recall_score, roc_auc_score)

from src.config import (BOOTSTRAP_ROUNDS, COST_FN, COST_FP, COST_SENSITIVITY_FN, SEED)
from src.features import GROUP, TARGET


def expected_cost(y_true: np.ndarray, proba: np.ndarray, threshold: float,
                  cost_fn: float = COST_FN, cost_fp: float = COST_FP) -> dict:
    """Missed churners and wasted calls at one threshold, priced in EGP."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    cost = fn * cost_fn + fp * cost_fp
    return {"threshold": float(threshold), "tp": int(tp), "fp": int(fp), "fn": int(fn),
            "tn": int(tn), "cost_egp": float(cost),
            "cost_per_customer": float(cost / len(y_true)),
            "n_called": int(tp + fp),
            "precision": float(tp / (tp + fp)) if (tp + fp) else float("nan"),
            "recall": float(tp / (tp + fn)) if (tp + fn) else float("nan")}


def curve_costs(y_true: np.ndarray, proba: np.ndarray, thresholds: np.ndarray,
                cost_fn: float = COST_FN, cost_fp: float = COST_FP) -> np.ndarray:
    """Expected cost at many thresholds at once, by walking the ranked list once."""
    order = np.argsort(-proba)
    ranked = y_true[order]
    cumulative_hits = np.cumsum(ranked)
    positions = (proba[None, :] >= thresholds[:, None]).sum(axis=1)
    positives = int(ranked.sum())
    costs = np.empty(len(thresholds), dtype=float)
    for i, called in enumerate(positions):
        tp = cumulative_hits[called - 1] if called > 0 else 0
        fp = called - tp
        fn = positives - tp
        costs[i] = fn * cost_fn + fp * cost_fp
    return costs


def scan_curve(y_true: np.ndarray, proba: np.ndarray, cost_fn: float = COST_FN,
               cost_fp: float = COST_FP) -> pd.DataFrame:
    """The full cost curve with its counts, vectorised so the bootstrap can afford many redraws."""
    grid = np.round(np.arange(0.02, 0.981, 0.01), 2)
    order = np.argsort(-proba)
    ranked = y_true[order]
    cumulative_hits = np.cumsum(ranked)
    # Count, for each threshold, how many rows score at or above it. The previous searchsorted
    # call was written against a descending array with negated bounds and returned 0 for every
    # threshold, so the whole curve read as "call nobody" and its minimum sat at the grid edge.
    called = (proba[None, :] >= grid[:, None]).sum(axis=1)
    positives = int(ranked.sum())
    tp = np.where(called > 0, cumulative_hits[np.maximum(called - 1, 0)], 0)
    fp = called - tp
    fn = positives - tp
    cost = fn * cost_fn + fp * cost_fp
    return pd.DataFrame({"threshold": grid, "called": called.astype(int), "tp": tp.astype(int),
                         "fp": fp.astype(int), "fn": fn.astype(int), "cost_egp": cost})


def break_even(cost_fn: float = COST_FN, cost_fp: float = COST_FP) -> float:
    """The probability at which calling costs the same as not calling."""
    return float(cost_fp / (cost_fn + cost_fp))


def threshold_scan(y_true: np.ndarray, proba: np.ndarray, cost_fn: float = COST_FN,
                   cost_fp: float = COST_FP) -> pd.DataFrame:
    grid = np.round(np.arange(0.02, 0.981, 0.01), 2)
    return pd.DataFrame([expected_cost(y_true, proba, t, cost_fn, cost_fp) for t in grid])


def pick_threshold(y_true: np.ndarray, proba: np.ndarray, cost_fn: float = COST_FN,
                   cost_fp: float = COST_FP) -> tuple[float, pd.DataFrame]:
    table = threshold_scan(y_true, proba, cost_fn, cost_fp)
    best = table.loc[table["cost_egp"].idxmin()]
    return float(best["threshold"]), table


def reference_costs(y_true: np.ndarray, cost_fn: float = COST_FN, cost_fp: float = COST_FP) -> dict:
    """The two do-nothing policies, so the rule's saving has something to be compared with."""
    churners = int(y_true.sum())
    stayers = int(len(y_true) - churners)
    return {"call_nobody_egp": float(churners * cost_fn),
            "call_everyone_egp": float(stayers * cost_fp),
            "n_churners": churners, "n_stayers": stayers,
            "call_nobody_calls": 0, "call_everyone_calls": int(len(y_true))}


def bootstrap_cost_band(y_true: np.ndarray, proba: np.ndarray, thresholds: np.ndarray,
                        rounds: int = BOOTSTRAP_ROUNDS, seed: int = SEED,
                        cost_fn: float = COST_FN, cost_fp: float = COST_FP) -> pd.DataFrame:
    """Resample the out-of-fold rows and price every threshold, so the chosen cutoff has an interval."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    draws = np.array([curve_costs(y_true[idx], proba[idx], thresholds, cost_fn, cost_fp)
                      for idx in (rng.integers(0, n, n) for _ in range(rounds))])
    chosen = thresholds[draws.argmin(axis=1)]
    return pd.DataFrame({
        "threshold": thresholds,
        "cost_low": np.quantile(draws, 0.05, axis=0),
        "cost_high": np.quantile(draws, 0.95, axis=0),
    }).assign(chosen_threshold_p05=float(np.quantile(chosen, 0.05)),
              chosen_threshold_p95=float(np.quantile(chosen, 0.95)),
              chosen_threshold_share_at_pick=float((chosen == thresholds[0]).mean()))


def capacity_policy(y_true: np.ndarray, proba: np.ndarray, budget: int,
                    cost_fn: float = COST_FN, cost_fp: float = COST_FP) -> dict:
    """Call the `budget` highest-risk customers, whatever the probability says."""
    order = np.argsort(-proba)
    chosen = order[:budget]
    tp = int(y_true[chosen].sum())
    fp = int(budget - tp)
    fn = int(y_true.sum() - tp)
    return {"budget": int(budget), "called": int(budget), "tp": tp, "fp": fp, "fn": fn,
            "precision": float(tp / budget) if budget else float("nan"),
            "recall": float(tp / int(y_true.sum())) if int(y_true.sum()) else float("nan"),
            "cost_egp": float(fn * cost_fn + fp * cost_fp),
            "lowest_probability_called": float(proba[chosen][-1]) if budget else float("nan")}


def random_policy(y_true: np.ndarray, budget: int, rounds: int = 400, seed: int = SEED,
                  cost_fn: float = COST_FN, cost_fp: float = COST_FP) -> dict:
    """What the same number of calls buys when the names are drawn at random, with an interval."""
    rng = np.random.default_rng(seed)
    positives = int(y_true.sum())
    recalls, costs = [], []
    for _ in range(rounds):
        picked = rng.choice(len(y_true), size=min(budget, len(y_true)), replace=False)
        tp = int(y_true[picked].sum())
        recalls.append(tp / positives)
        costs.append((positives - tp) * cost_fn + (len(picked) - tp) * cost_fp)
    return {"budget": int(budget), "recall_mean": float(np.mean(recalls)),
            "recall_low": float(np.quantile(recalls, 0.025)),
            "recall_high": float(np.quantile(recalls, 0.975)),
            "cost_mean": float(np.mean(costs)),
            "cost_low": float(np.quantile(costs, 0.025)),
            "cost_high": float(np.quantile(costs, 0.975)),
            "rounds": rounds}


def cost_sensitivity(y_true: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    """How the chosen cutoff moves when the price of a missed churner is wrong by a third."""
    rows = []
    for cost_fn in COST_SENSITIVITY_FN:
        threshold, table = pick_threshold(y_true, proba, cost_fn=cost_fn, cost_fp=COST_FP)
        best = table.loc[table["cost_egp"].idxmin()]
        rows.append({"cost_fn_egp": float(cost_fn), "cost_fp_egp": float(COST_FP),
                     "break_even_probability": break_even(cost_fn, COST_FP),
                     "threshold": float(threshold), "n_called": int(best["n_called"]),
                     "cost_egp": float(best["cost_egp"])})
    return pd.DataFrame(rows)


def lift_table(y_true: np.ndarray, proba: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Churn rate and capture in each tenth of the ranked list, highest risk first."""
    order = np.argsort(-proba)
    y_sorted = y_true[order]
    chunks = np.array_split(np.arange(len(y_sorted)), bins)
    rows, captured, cumulative = [], 0, []
    for index, chunk in enumerate(chunks, start=1):
        hits = int(y_sorted[chunk].sum())
        captured += hits
        cumulative.append(captured / int(y_true.sum()))
        rows.append({"decile": index, "n": int(len(chunk)), "churners": hits,
                     "churn_rate": float(hits / len(chunk)),
                     "cumulative_capture": float(captured / int(y_true.sum())),
                     "lift_over_base": float((hits / len(chunk)) / y_true.mean())})
    return pd.DataFrame(rows)


def reliability(proba: np.ndarray, y: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    frac_pos, mean_pred = calibration_curve(y, proba, n_bins=n_bins, strategy="quantile")
    return pd.DataFrame({"mean_predicted": mean_pred, "observed_rate": frac_pos})


def calibration_by_contract(df: pd.DataFrame, proba: np.ndarray) -> pd.DataFrame:
    """Brier score and mean predicted against observed, per contract type."""
    frame = df[[TARGET, "contract"]].copy()
    frame["proba"] = proba
    rows = []
    for name, block in frame.groupby("contract"):
        rows.append({"contract": name, "n": int(len(block)),
                     "mean_predicted": float(block["proba"].mean()),
                     "observed_rate": float(block[TARGET].mean()),
                     "brier": float(brier_score_loss(block[TARGET], block["proba"]))})
    rows.append({"contract": "all", "n": int(len(frame)),
                 "mean_predicted": float(frame["proba"].mean()),
                 "observed_rate": float(frame[TARGET].mean()),
                 "brier": float(brier_score_loss(frame[TARGET], frame["proba"]))})
    return pd.DataFrame(rows)


def bootstrap_mean_ci(values: np.ndarray, rounds: int = 800, seed: int = SEED) -> tuple[float, float]:
    if len(values) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(rounds)]
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def fairness_by_age(df: pd.DataFrame, proba: np.ndarray, threshold: float) -> tuple[pd.DataFrame, dict]:
    """Selection rate, recall and false-positive rate per age band, each with a bootstrap interval."""
    frame = df[[GROUP, TARGET]].copy()
    frame["proba"] = proba
    frame["selected"] = (frame["proba"] >= threshold).astype(int)
    rows = []
    for group, block in frame.groupby(GROUP):
        sel_lo, sel_hi = bootstrap_mean_ci(block["selected"].to_numpy(dtype=float))
        churners = block[block[TARGET] == 1]
        stayers = block[block[TARGET] == 0]
        rec_lo, rec_hi = bootstrap_mean_ci(churners["selected"].to_numpy(dtype=float))
        fpr_lo, fpr_hi = bootstrap_mean_ci(stayers["selected"].to_numpy(dtype=float))
        rows.append({
            "age_group": group, "n": int(len(block)),
            "base_rate": float(block[TARGET].mean()),
            "selection_rate": float(block["selected"].mean()),
            "selection_ci_low": sel_lo, "selection_ci_high": sel_hi,
            "recall": float(churners["selected"].mean()) if len(churners) else float("nan"),
            "recall_ci_low": rec_lo, "recall_ci_high": rec_hi,
            "false_positive_rate": float(stayers["selected"].mean()) if len(stayers) else float("nan"),
            "fpr_ci_low": fpr_lo, "fpr_ci_high": fpr_hi,
        })
    table = pd.DataFrame(rows).sort_values("age_group").reset_index(drop=True)
    gaps = {
        "selection_rate_gap": float(table["selection_rate"].max() - table["selection_rate"].min()),
        "disparate_impact_ratio": float(table["selection_rate"].min() / table["selection_rate"].max()),
        "recall_gap": float(table["recall"].max() - table["recall"].min()),
        "false_positive_rate_gap": float(table["false_positive_rate"].max()
                                         - table["false_positive_rate"].min()),
    }
    return table, gaps


def segment_errors(df: pd.DataFrame, proba: np.ndarray, threshold: float,
                   segment: str) -> pd.DataFrame:
    """Error rate, recall and precision per segment, with intervals and a small-segment flag."""
    frame = df.copy()
    frame["proba"] = proba
    frame["pred"] = (frame["proba"] >= threshold).astype(int)
    frame["wrong"] = (frame["pred"] != frame[TARGET]).astype(int)
    rows = []
    for name, block in frame.groupby(segment):
        tp = int(((block["pred"] == 1) & (block[TARGET] == 1)).sum())
        fp = int(((block["pred"] == 1) & (block[TARGET] == 0)).sum())
        fn = int(((block["pred"] == 0) & (block[TARGET] == 1)).sum())
        churners = block[block[TARGET] == 1]
        called = block[block["pred"] == 1]
        rec_lo, rec_hi = bootstrap_mean_ci((churners["pred"] == 1).to_numpy(dtype=float))
        prec_lo, prec_hi = bootstrap_mean_ci((called[TARGET] == 1).to_numpy(dtype=float))
        auc = (float(roc_auc_score(block[TARGET], block["proba"]))
               if block[TARGET].nunique() == 2 else float("nan"))
        rows.append({
            "segment": str(name), "n": int(len(block)), "auc": auc,
            "churn_rate": float(block[TARGET].mean()),
            "error_rate": float(block["wrong"].mean()),
            "recall": tp / (tp + fn) if (tp + fn) else float("nan"),
            "recall_ci_low": rec_lo, "recall_ci_high": rec_hi,
            "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
            "precision_ci_low": prec_lo, "precision_ci_high": prec_hi,
            "missed": fn, "false_alarms": fp,
            "small_segment": bool(len(block) < 150),
        })
    return pd.DataFrame(rows).sort_values("error_rate", ascending=False).reset_index(drop=True)


def test_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float,
                 cost_fn: float = COST_FN, cost_fp: float = COST_FP) -> dict:
    """The one look at the test rows: ranking quality and the frozen rule's bill."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "cost_egp": float(fn * cost_fn + fp * cost_fp),
        "cost_per_customer": float((fn * cost_fn + fp * cost_fp) / len(y_true)),
        "n_called": int(pred.sum()),
        "base_rate": float(np.mean(y_true)),
        "n": int(len(y_true)),
        "constant_score_pr_auc": float(np.mean(y_true)),
    }
