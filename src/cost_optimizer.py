"""Asymmetric cost threshold optimizer for predictive maintenance alarms."""

from __future__ import annotations

import numpy as np


def compute_expected_cost(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    false_negative_cost: float = 50_000.0,
    false_positive_cost: float = 1_000.0,
) -> dict[str, float | int]:
    """Compute total and per-sample expected maintenance cost at a given threshold."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    preds = (y_p >= threshold).astype(int)

    tp = int(np.sum((preds == 1) & (y_t == 1)))
    fp = int(np.sum((preds == 1) & (y_t == 0)))
    fn = int(np.sum((preds == 0) & (y_t == 1)))
    tn = int(np.sum((preds == 0) & (y_t == 0)))

    total_cost = float(fn * false_negative_cost + fp * false_positive_cost)
    n = max(1, len(y_t))
    return {
        "threshold": float(threshold),
        "total_cost": total_cost,
        "expected_cost_per_cycle": total_cost / n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def optimize_cost_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    false_negative_cost: float = 50_000.0,
    false_positive_cost: float = 1_000.0,
    thresholds: np.ndarray | None = None,
) -> dict[str, object]:
    """Find the probability threshold minimizing asymmetric maintenance cost.

    Compares the optimal threshold against a naive 0.50 decision threshold.
    """
    grid = thresholds if thresholds is not None else np.linspace(0.01, 0.99, 99)
    best_eval: dict[str, float | int] | None = None

    for th in grid:
        res = compute_expected_cost(
            y_true,
            y_prob,
            float(th),
            false_negative_cost=false_negative_cost,
            false_positive_cost=false_positive_cost,
        )
        if best_eval is None or res["total_cost"] < best_eval["total_cost"]:
            best_eval = res

    assert best_eval is not None
    naive_eval = compute_expected_cost(
        y_true,
        y_prob,
        0.50,
        false_negative_cost=false_negative_cost,
        false_positive_cost=false_positive_cost,
    )

    savings = float(naive_eval["total_cost"] - best_eval["total_cost"])
    savings_pct = (
        (savings / float(naive_eval["total_cost"]) * 100.0)
        if float(naive_eval["total_cost"]) > 0
        else 0.0
    )

    sample_thresholds = [0.05, 0.10, 0.20, 0.30, 0.50, 0.70]
    tradeoff_table = [
        compute_expected_cost(
            y_true,
            y_prob,
            t,
            false_negative_cost=false_negative_cost,
            false_positive_cost=false_positive_cost,
        )
        for t in sample_thresholds
    ]

    return {
        "optimal_threshold": float(best_eval["threshold"]),
        "optimal_cost": float(best_eval["total_cost"]),
        "optimal_cost_per_cycle": float(best_eval["expected_cost_per_cycle"]),
        "naive_threshold": 0.50,
        "naive_cost": float(naive_eval["total_cost"]),
        "naive_cost_per_cycle": float(naive_eval["expected_cost_per_cycle"]),
        "cost_savings": savings,
        "savings_pct": round(savings_pct, 2),
        "optimal_metrics": best_eval,
        "naive_metrics": naive_eval,
        "tradeoff_table": tradeoff_table,
    }


def classify_alarm_level(failure_prob: float, optimal_threshold: float) -> str:
    """Map predicted failure probability and optimal threshold to an operational alarm."""
    if failure_prob >= max(optimal_threshold * 1.5, 0.65):
        return "CRITICAL"
    if failure_prob >= optimal_threshold:
        return "ALERT"
    if failure_prob >= optimal_threshold * 0.6:
        return "WATCH"
    return "NORMAL"

