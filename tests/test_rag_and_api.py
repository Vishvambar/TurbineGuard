"""Tests for 15-query SOP-RAG Recall@3, mandatory citations, and FastAPI endpoints."""

from __future__ import annotations

import re

from fastapi.testclient import TestClient

from api.server import app
from eval.rag_eval import evaluate_rag
from src.generate_cmapss_sample import generate_cmapss_dataset


def test_rag_eval_recall_and_citations():
    report = evaluate_rag(sops_dir="docs/sops", top_k=3)
    assert report["n_queries"] == 15
    assert report["recall_at_3"] >= 0.80
    assert report["citation_grounding_rate"] == 1.0

    citation_pattern = re.compile(r"^\[.+\.md#.+\]$")
    for row in report["per_query"]:
        assert len(row["citations"]) == 3
        for cit in row["citations"]:
            assert citation_pattern.match(cit)


def test_fastapi_health_predict_and_drift_endpoints():
    df = generate_cmapss_dataset(n_units=1, min_cycles=30, max_cycles=30, missing_rate=0.0, seed=5)
    cycles_payload = df.drop(columns=["unit_id"]).to_dict(orient="records")

    with TestClient(app) as client:
        # 1. Health check
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert 0.0 < health_data["optimal_threshold"] < 1.0

        # 2. Predict endpoint
        pred_resp = client.post(
            "/api/v1/predict",
            json={"unit_id": 99, "cycles": cycles_payload},
        )
        assert pred_resp.status_code == 200
        pred_data = pred_resp.json()
        assert pred_data["unit_id"] == 99
        assert 0.0 <= pred_data["predicted_rul"] <= 125.0
        assert 0.0 <= pred_data["failure_probability_30d"] <= 1.0
        assert pred_data["alarm_level"] in {"NORMAL", "WATCH", "ALERT", "CRITICAL"}
        assert len(pred_data["sop_action_plan"]["citations"]) >= 1

        # 3. Drift monitor endpoint with injected shift on sensor_4
        shifted_readings = [dict(r, sensor_4=r["sensor_4"] + 25.0) for r in cycles_payload]
        drift_resp = client.post(
            "/api/v1/monitor/drift",
            json={"readings": shifted_readings},
        )
        assert drift_resp.status_code == 200
        drift_data = drift_resp.json()
        assert drift_data["overall_status"] == "DRIFT_ALERT"
        assert "sensor_4" in drift_data["alert_sensors"]

