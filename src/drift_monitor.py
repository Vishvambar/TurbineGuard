"""Deterministic PSI and two-sample KS-test sensor drift monitor."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.data_pipeline import KEY_SENSORS


def compute_psi(
    baseline: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) using baseline quantile bins."""
    base = np.asarray(baseline, dtype=float)
    curr = np.asarray(current, dtype=float)
    base = base[~np.isnan(base)]
    curr = curr[~np.isnan(curr)]

    if len(base) == 0 or len(curr) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(base, quantiles))
    if len(edges) < 2:
        # Constant baseline; check if current differs materially
        if np.allclose(curr, base[0], atol=1e-9):
            return 0.0
        return 1.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    base_counts, _ = np.histogram(base, bins=edges)
    curr_counts, _ = np.histogram(curr, bins=edges)

    base_pct = np.clip(base_counts / max(1, len(base)), eps, None)
    curr_pct = np.clip(curr_counts / max(1, len(curr)), eps, None)

    psi = float(np.sum((curr_pct - base_pct) * np.log(curr_pct / base_pct)))
    return max(0.0, psi)


def classify_sensor_drift(
    psi: float,
    ks_pvalue: float,
    psi_warning: float = 0.10,
    psi_alert: float = 0.25,
    ks_alpha: float = 0.01,
) -> str:
    """Classify sensor drift into OK, WARNING, or DRIFT_ALERT."""
    if psi >= psi_alert or (ks_pvalue < ks_alpha and psi >= psi_warning):
        return "DRIFT_ALERT"
    if psi >= psi_warning or (ks_pvalue < ks_alpha and psi >= 0.05):
        return "WARNING"
    return "OK"


def monitor_drift(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    sensors: list[str] | None = None,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Run PSI and KS-test drift checks across sensors and return structured JSON report."""
    target_sensors = sensors or [
        s for s in KEY_SENSORS if s in baseline_df.columns and s in current_df.columns
    ]

    sensor_reports: dict[str, dict[str, Any]] = {}
    drifting_sensors: list[str] = []
    alert_sensors: list[str] = []

    for sensor in target_sensors:
        base_vals = baseline_df[sensor].dropna().to_numpy(dtype=float)
        curr_vals = current_df[sensor].dropna().to_numpy(dtype=float)
        if len(base_vals) == 0 or len(curr_vals) == 0:
            continue

        psi = compute_psi(base_vals, curr_vals, n_bins=n_bins)
        ks_res = ks_2samp(base_vals, curr_vals)
        ks_stat = float(ks_res.statistic)
        ks_pval = float(ks_res.pvalue)
        status = classify_sensor_drift(psi, ks_pval)

        if status in ("WARNING", "DRIFT_ALERT"):
            drifting_sensors.append(sensor)
        if status == "DRIFT_ALERT":
            alert_sensors.append(sensor)

        sensor_reports[sensor] = {
            "psi": round(psi, 4),
            "ks_statistic": round(ks_stat, 4),
            "ks_pvalue": round(ks_pval, 6),
            "baseline_mean": round(float(np.mean(base_vals)), 4),
            "current_mean": round(float(np.mean(curr_vals)), 4),
            "status": status,
        }

    if alert_sensors:
        overall_status = "DRIFT_ALERT"
    elif drifting_sensors:
        overall_status = "WARNING"
    else:
        overall_status = "OK"

    return {
        "overall_status": overall_status,
        "n_baseline_rows": int(len(baseline_df)),
        "n_current_rows": int(len(current_df)),
        "drifting_sensors": drifting_sensors,
        "alert_sensors": alert_sensors,
        "sensors": sensor_reports,
    }
