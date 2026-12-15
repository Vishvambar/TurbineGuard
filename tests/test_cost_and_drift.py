"""Tests for asymmetric cost optimizer and PSI/KS sensor drift monitor."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.cost_optimizer import classify_alarm_level, optimize_cost_threshold
from src.drift_monitor import compute_psi, monitor_drift


def test_asymmetric_cost_optimizer_beats_naive_threshold():
    rng = np.random.default_rng(42)
    # Realistic calibrated probabilities where positives have probs 0.25..0.90
    y_true = np.array([1] * 30 + [0] * 170)
    y_prob = np.concatenate(
        [
            rng.uniform(0.20, 0.90, size=30),
            rng.uniform(0.01, 0.35, size=170),
        ]
    )

    res = optimize_cost_threshold(
        y_true,
        y_prob,
        false_negative_cost=50_000.0,
        false_positive_cost=1_000.0,
    )
    assert res["optimal_threshold"] < 0.50
    assert res["optimal_cost"] < res["naive_cost"]
    assert res["cost_savings"] > 0.0
    assert classify_alarm_level(0.85, float(res["optimal_threshold"])) == "CRITICAL"
    assert classify_alarm_level(0.01, float(res["optimal_threshold"])) == "NORMAL"


def test_drift_monitor_flags_injected_sensor_shift():
    rng = np.random.default_rng(123)
    n = 1000
    baseline = pd.DataFrame(
        {
            "sensor_2": rng.normal(642.0, 0.35, size=n),
            "sensor_4": rng.normal(1400.0, 4.0, size=n),
            "sensor_7": rng.normal(554.0, 0.45, size=n),
        }
    )

    # Unshifted batch should be OK
    nominal = pd.DataFrame(
        {
            "sensor_2": rng.normal(642.0, 0.35, size=500),
            "sensor_4": rng.normal(1400.0, 4.0, size=500),
            "sensor_7": rng.normal(554.0, 0.45, size=500),
        }
    )
    ok_report = monitor_drift(baseline, nominal, sensors=["sensor_2", "sensor_4", "sensor_7"])
    assert ok_report["overall_status"] == "OK"
    assert ok_report["alert_sensors"] == []

    # Injected +15 degR shift on sensor_4 and -2.5 psi shift on sensor_7
    shifted = nominal.copy()
    shifted["sensor_4"] += 15.0
    shifted["sensor_7"] -= 2.5

    drift_report = monitor_drift(baseline, shifted, sensors=["sensor_2", "sensor_4", "sensor_7"])
    assert drift_report["overall_status"] == "DRIFT_ALERT"
    assert "sensor_4" in drift_report["alert_sensors"]
    assert "sensor_7" in drift_report["alert_sensors"]
    assert compute_psi(baseline["sensor_4"].to_numpy(), shifted["sensor_4"].to_numpy()) >= 0.25
