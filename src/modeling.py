"""RUL regression & 30-cycle failure classification modeling pipeline."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.cost_optimizer import compute_expected_cost, optimize_cost_threshold
from src.data_pipeline import KEY_SENSORS, prepare_pipeline
from src.mlflow_tracker import OptionalMLflowTracker

logger = logging.getLogger(__name__)


def nasa_asymmetric_score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute NASA C-MAPSS asymmetric RUL scoring function (penalizes late predictions)."""
    diff = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    scores = np.where(diff < 0, np.exp(-diff / 13.0) - 1.0, np.exp(diff / 10.0) - 1.0)
    return {
        "nasa_score_sum": float(np.sum(scores)),
        "nasa_score_mean": float(np.mean(scores)),
    }


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, and NASA asymmetric score."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_pred, dtype=float), 0.0, 125.0)
    nasa = nasa_asymmetric_score(y_t, y_p)
    return {
        "rmse": float(root_mean_squared_error(y_t, y_p)),
        "mae": float(mean_absolute_error(y_t, y_p)),
        **nasa,
    }


def evaluate_classification(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute PR-AUC and ROC-AUC for 30-cycle failure prediction."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    pr_auc = float(average_precision_score(y_t, y_p)) if len(np.unique(y_t)) > 1 else 0.0
    roc_auc = float(roc_auc_score(y_t, y_p)) if len(np.unique(y_t)) > 1 else 0.0
    return {"pr_auc": pr_auc, "roc_auc": roc_auc}


def _build_gbdt_models(seed: int, use_lightgbm: bool) -> tuple[Any, Any, str]:
    if use_lightgbm:
        try:
            from lightgbm import LGBMClassifier, LGBMRegressor  # type: ignore[import-not-found]

            reg = LGBMRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                random_state=seed,
                verbose=-1,
            )
            clf = LGBMClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                class_weight="balanced",
                random_state=seed,
                verbose=-1,
            )
            return reg, clf, "LightGBM"
        except ImportError:
            logger.info("LightGBM not installed; using HistGradientBoosting.")

    reg = HistGradientBoostingRegressor(
        max_iter=200,
        max_depth=5,
        learning_rate=0.05,
        min_samples_leaf=20,
        random_state=seed,
    )
    clf = HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=5,
        learning_rate=0.05,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=seed,
    )
    return reg, clf, "HistGradientBoosting"


def train_and_evaluate(
    data_path: str | Path | None = "data/sample_cmapss_40.txt",
    model_output_path: str | Path = "models/turbineguard_bundle.joblib",
    report_path: str | Path = "reports/evaluation_summary.json",
    use_lightgbm: bool = False,
    false_negative_cost: float = 50_000.0,
    false_positive_cost: float = 1_000.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Train baseline and GBDT models, optimize cost threshold on val, and evaluate on test."""
    data = prepare_pipeline(data_path=data_path, seed=seed)
    train_df: pd.DataFrame = data["train_df"]  # type: ignore[assignment]
    val_df: pd.DataFrame = data["val_df"]  # type: ignore[assignment]
    test_df: pd.DataFrame = data["test_df"]  # type: ignore[assignment]
    feature_cols: list[str] = data["feature_cols"]  # type: ignore[assignment]

    X_train, y_train_rul, y_train_clf = (
        train_df[feature_cols].to_numpy(),
        train_df["rul"].to_numpy(),
        train_df["failure_within_30"].to_numpy(),
    )
    X_val, y_val_rul, y_val_clf = (
        val_df[feature_cols].to_numpy(),
        val_df["rul"].to_numpy(),
        val_df["failure_within_30"].to_numpy(),
    )
    X_test, y_test_rul, y_test_clf = (
        test_df[feature_cols].to_numpy(),
        test_df["rul"].to_numpy(),
        test_df["failure_within_30"].to_numpy(),
    )

    # 1. Baseline models
    baseline_reg = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0))])
    baseline_clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "logreg",
                LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
            ),
        ]
    )
    baseline_reg.fit(X_train, y_train_rul)
    baseline_clf.fit(X_train, y_train_clf)

    # 2. GBDT models
    gbdt_reg, gbdt_clf, gbdt_name = _build_gbdt_models(seed=seed, use_lightgbm=use_lightgbm)
    gbdt_reg.fit(X_train, y_train_rul)
    gbdt_clf.fit(X_train, y_train_clf)

    # Evaluate on test set
    base_test_rul_pred = baseline_reg.predict(X_test)
    base_test_prob = baseline_clf.predict_proba(X_test)[:, 1]
    gbdt_test_rul_pred = gbdt_reg.predict(X_test)
    gbdt_test_prob = gbdt_clf.predict_proba(X_test)[:, 1]

    baseline_metrics = {
        **evaluate_regression(y_test_rul, base_test_rul_pred),
        **evaluate_classification(y_test_clf, base_test_prob),
    }
    gbdt_metrics = {
        **evaluate_regression(y_test_rul, gbdt_test_rul_pred),
        **evaluate_classification(y_test_clf, gbdt_test_prob),
    }

    # 3. Optimize cost threshold strictly on validation set, then evaluate on test set
    gbdt_val_prob = gbdt_clf.predict_proba(X_val)[:, 1]
    val_cost_opt = optimize_cost_threshold(
        y_val_clf,
        gbdt_val_prob,
        false_negative_cost=false_negative_cost,
        false_positive_cost=false_positive_cost,
    )
    frozen_threshold = float(val_cost_opt["optimal_threshold"])

    test_opt_eval = compute_expected_cost(
        y_test_clf,
        gbdt_test_prob,
        threshold=frozen_threshold,
        false_negative_cost=false_negative_cost,
        false_positive_cost=false_positive_cost,
    )
    test_naive_eval = compute_expected_cost(
        y_test_clf,
        gbdt_test_prob,
        threshold=0.50,
        false_negative_cost=false_negative_cost,
        false_positive_cost=false_positive_cost,
    )
    test_savings = float(test_naive_eval["total_cost"] - test_opt_eval["total_cost"])
    test_savings_pct = (
        round(test_savings / float(test_naive_eval["total_cost"]) * 100.0, 2)
        if float(test_naive_eval["total_cost"]) > 0
        else 0.0
    )

    # Save training sensor baseline for drift monitoring
    baseline_sensor_df = train_df[KEY_SENSORS].copy()

    bundle = {
        "baseline_reg": baseline_reg,
        "baseline_clf": baseline_clf,
        "gbdt_reg": gbdt_reg,
        "gbdt_clf": gbdt_clf,
        "gbdt_name": gbdt_name,
        "feature_cols": feature_cols,
        "key_sensors": KEY_SENSORS,
        "optimal_threshold": frozen_threshold,
        "baseline_sensor_df": baseline_sensor_df,
    }
    model_path = Path(model_output_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)

    summary: dict[str, Any] = {
        "dataset": {
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "train_units": int(train_df["unit_id"].nunique()),
            "val_units": int(val_df["unit_id"].nunique()),
            "test_units": int(test_df["unit_id"].nunique()),
            "n_features": len(feature_cols),
        },
        "models": {
            "baseline_ridge_logreg": baseline_metrics,
            gbdt_name: gbdt_metrics,
        },
        "cost_optimization": {
            "false_negative_cost": false_negative_cost,
            "false_positive_cost": false_positive_cost,
            "val_optimal_threshold": frozen_threshold,
            "val_cost_savings": float(val_cost_opt["cost_savings"]),
            "test_optimal_cost": float(test_opt_eval["total_cost"]),
            "test_naive_cost": float(test_naive_eval["total_cost"]),
            "test_cost_savings": test_savings,
            "test_savings_pct": test_savings_pct,
            "test_optimal_confusion": test_opt_eval,
            "test_naive_confusion": test_naive_eval,
            "val_tradeoff_table": val_cost_opt["tradeoff_table"],
        },
    }

    rep_path = Path(report_path)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(summary, indent=2))

    tracker = OptionalMLflowTracker()
    with tracker.start_run(f"train_{gbdt_name}"):
        tracker.log_params({"gbdt_name": gbdt_name, "n_features": len(feature_cols), "seed": seed})
        tracker.log_metrics(
            {
                "baseline_rmse": baseline_metrics["rmse"],
                "gbdt_rmse": gbdt_metrics["rmse"],
                "gbdt_pr_auc": gbdt_metrics["pr_auc"],
                "optimal_threshold": frozen_threshold,
                "test_cost_savings": test_savings,
            }
        )
        tracker.log_artifact(rep_path)

    return summary


if __name__ == "__main__":
    res = train_and_evaluate()
    print(json.dumps(res["models"], indent=2))
    print("Test cost savings:", res["cost_optimization"]["test_cost_savings"])

