"""15-query automated evaluation harness for TurbineGuard SOP-RAG."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.sop_rag import HybridSOPRetriever, load_sop_chunks

EVAL_QUERIES: list[dict[str, Any]] = [
    {
        "id": "Q01",
        "query": "sensor_4 LPT outlet temperature T50 overtemperature EGT margin",
        "expected_doc": "sop-01-lpt-exhaust-overtemp.md",
    },
    {
        "id": "Q02",
        "query": "hot section borescope inspection nozzle guide vanes thermal cracking",
        "expected_doc": "sop-01-lpt-exhaust-overtemp.md",
    },
    {
        "id": "Q03",
        "query": "sensor_7 P30 pressure drop and sensor_3 T30 rise compressor fouling",
        "expected_doc": "sop-02-hpc-compressor-fouling.md",
    },
    {
        "id": "Q04",
        "query": "on-wing demineralized water compressor wash IGV salt buildup",
        "expected_doc": "sop-02-hpc-compressor-fouling.md",
    },
    {
        "id": "Q05",
        "query": "sensor_2 T24 LPC outlet temperature drift booster bleed valve VIGV",
        "expected_doc": "sop-03-lpc-outlet-temp-drift.md",
    },
    {
        "id": "Q06",
        "query": "sensor_8 Nf sensor_13 NRf fan speed anomaly rotor vibration trim balance",
        "expected_doc": "sop-04-fan-speed-and-vibration.md",
    },
    {
        "id": "Q07",
        "query": "N1 monopole speed probe air gap bird strike FOD fan blades",
        "expected_doc": "sop-04-fan-speed-and-vibration.md",
    },
    {
        "id": "Q08",
        "query": "sensor_9 Nc sensor_14 NRc core speed overspeed N2 governor VSV",
        "expected_doc": "sop-05-core-speed-overspeed.md",
    },
    {
        "id": "Q09",
        "query": "sensor_11 Ps30 static pressure rise compressor stall surge margin",
        "expected_doc": "sop-06-static-pressure-surge.md",
    },
    {
        "id": "Q10",
        "query": "HPC handling bleed valves 2.5 2.9 stage stuck closed",
        "expected_doc": "sop-06-static-pressure-surge.md",
    },
    {
        "id": "Q11",
        "query": "sensor_12 phi fuel flow ratio drop fuel nozzle coking HMU",
        "expected_doc": "sop-07-fuel-flow-ratio-anomaly.md",
    },
    {
        "id": "Q12",
        "query": "sensor_15 BPR bypass ratio drift splitter lip seal abradable rub strip",
        "expected_doc": "sop-08-bypass-ratio-degradation.md",
    },
    {
        "id": "Q13",
        "query": "sensor_17 bleed enthalpy rise PRSOV V-band clamps ECS precooler leak",
        "expected_doc": "sop-09-bleed-enthalpy-leak.md",
    },
    {
        "id": "Q14",
        "query": "sensor_20 W31 sensor_21 W32 HPT LPT coolant bleed airflow drop",
        "expected_doc": "sop-10-coolant-airflow-loss.md",
    },
    {
        "id": "Q15",
        "query": "turbine cooling air TCA modulation valve blade cooling holes blockage",
        "expected_doc": "sop-10-coolant-airflow-loss.md",
    },
]


def evaluate_rag(sops_dir: str | Path = "docs/sops", top_k: int = 3) -> dict[str, Any]:
    """Run 15-query evaluation computing Recall@3, MRR, and citation grounding rate."""
    retriever = HybridSOPRetriever(sops_dir=sops_dir)
    valid_citations = {c.citation for c in load_sop_chunks(sops_dir)}

    hits_at_k = 0
    reciprocal_ranks: list[float] = []
    grounded_count = 0
    total_returned = 0
    per_query: list[dict[str, Any]] = []

    for item in EVAL_QUERIES:
        results = retriever.retrieve(item["query"], top_k=top_k)
        retrieved_docs = [str(r["source_file"]) for r in results]
        citations = [str(r["citation"]) for r in results]

        total_returned += len(citations)
        grounded_count += sum(1 for c in citations if c in valid_citations)

        rr = 0.0
        hit = False
        for rank, doc in enumerate(retrieved_docs, start=1):
            if doc == item["expected_doc"]:
                rr = 1.0 / rank
                hit = True
                break
        if hit:
            hits_at_k += 1
        reciprocal_ranks.append(rr)

        per_query.append(
            {
                "id": item["id"],
                "expected_doc": item["expected_doc"],
                "retrieved_docs": retrieved_docs,
                "citations": citations,
                "hit_at_3": hit,
                "reciprocal_rank": round(rr, 4),
            }
        )

    n = len(EVAL_QUERIES)
    return {
        "n_queries": n,
        "top_k": top_k,
        "recall_at_3": round(hits_at_k / n, 4),
        "mrr": round(sum(reciprocal_ranks) / n, 4),
        "citation_grounding_rate": round(grounded_count / max(1, total_returned), 4),
        "per_query": per_query,
    }


if __name__ == "__main__":
    report = evaluate_rag()
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "per_query"},
            indent=2,
        )
    )

