"""FastAPI inference and drift monitoring service for TurbineGuard."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.cost_optimizer import classify_alarm_level
from src.data_pipeline import KEY_SENSORS, engineer_sql_features
from src.drift_monitor import monitor_drift
from src.generate_cmapss_sample import OP_COLS, SENSOR_COLS
from src.modeling import train_and_evaluate
from src.sop_rag import HybridSOPRetriever

MODEL_BUNDLE_PATH = Path("models/turbineguard_bundle.joblib")
SOPS_DIR = Path("docs/sops")


class PredictRequest(BaseModel):
    unit_id: int = Field(..., ge=1, description="Engine unit identifier")
    cycles: list[dict[str, float]] = Field(
        ...,
        min_length=1,
        description="Recent cycle telemetry dicts containing 'cycle' and sensor readings.",
    )


class DriftMonitorRequest(BaseModel):
    readings: list[dict[str, float]] = Field(
        ...,
        min_length=5,
        description="Batch of live sensor readings to compare against training baseline.",
    )


class _AppState:
    bundle: dict[str, Any] | None = None
    retriever: HybridSOPRetriever | None = None


_state = _AppState()


def _ensure_loaded() -> tuple[dict[str, Any], HybridSOPRetriever]:
    if _state.bundle is None:
        if not MODEL_BUNDLE_PATH.exists():
            train_and_evaluate(model_output_path=MODEL_BUNDLE_PATH)
        _state.bundle = joblib.load(MODEL_BUNDLE_PATH)
    if _state.retriever is None:
        _state.retriever = HybridSOPRetriever(sops_dir=SOPS_DIR)
    return _state.bundle, _state.retriever


@asynccontextmanager
async def lifespan(_: FastAPI):
    _ensure_loaded()
    yield


app = FastAPI(
    title="TurbineGuard API",
    version="0.1.0",
    description="Predictive Maintenance, Drift Monitoring & Evaluated SOP-RAG Service",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, Any]:
    bundle, _ = _ensure_loaded()
    return {
        "status": "ok",
        "model_type": bundle["gbdt_name"],
        "optimal_threshold": float(bundle["optimal_threshold"]),
    }


@app.post("/api/v1/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    bundle, retriever = _ensure_loaded()

    df = pd.DataFrame(req.cycles)
    df["unit_id"] = req.unit_id
    if "cycle" not in df.columns:
        df["cycle"] = np.arange(1, len(df) + 1)

    for col in OP_COLS + SENSOR_COLS:
        if col not in df.columns:
            df[col] = np.nan

    # Fill missing sensors with baseline medians before SQL feature engineering
    baseline_df: pd.DataFrame = bundle["baseline_sensor_df"]
    for s in SENSOR_COLS:
        if df[s].isna().all():
            default_val = float(baseline_df[s].median()) if s in baseline_df.columns else 0.0
            df[s] = default_val

    feat_df = engineer_sql_features(df, sensors=KEY_SENSORS, window=5)
    feature_cols: list[str] = bundle["feature_cols"]
    latest_row = feat_df.iloc[[-1]][feature_cols].to_numpy()

    predicted_rul = float(np.clip(bundle["gbdt_reg"].predict(latest_row)[0], 0.0, 125.0))
    failure_prob = float(bundle["gbdt_clf"].predict_proba(latest_row)[0, 1])
    opt_th = float(bundle["optimal_threshold"])
    alarm_level = classify_alarm_level(failure_prob, opt_th)

    # Identify sensors deviating >2 std from training baseline in latest cycle
    drifting_sensors: list[str] = []
    latest_raw = feat_df.iloc[-1]
    for s in KEY_SENSORS:
        b_mean = float(baseline_df[s].mean())
        b_std = max(1e-6, float(baseline_df[s].std()))
        if abs(float(latest_raw[s]) - b_mean) > 2.0 * b_std:
            drifting_sensors.append(s)

    sop_plan = retriever.recommend_actions(
        alarm_level=alarm_level,
        drifting_sensors=drifting_sensors,
        top_k=3,
    )

    return {
        "unit_id": req.unit_id,
        "latest_cycle": int(latest_raw["cycle"]),
        "predicted_rul": round(predicted_rul, 2),
        "failure_probability_30d": round(failure_prob, 4),
        "optimal_threshold": opt_th,
        "alarm_level": alarm_level,
        "anomalous_sensors": drifting_sensors,
        "sop_action_plan": sop_plan,
    }


@app.post("/api/v1/monitor/drift")
def monitor_drift_endpoint(req: DriftMonitorRequest) -> dict[str, Any]:
    bundle, _ = _ensure_loaded()
    baseline_df: pd.DataFrame = bundle["baseline_sensor_df"]
    current_df = pd.DataFrame(req.readings)
    if current_df.empty:
        raise HTTPException(status_code=400, detail="Readings batch cannot be empty.")
    return monitor_drift(baseline_df, current_df)

