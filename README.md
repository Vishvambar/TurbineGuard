# TurbineGuard

Production-grade **Predictive Maintenance**, **Sensor Drift Monitoring**, and **Evaluated SOP-RAG** system for turbofan engine telemetry (NASA C-MAPSS FD001 format).

## Architecture

```
Raw Telemetry (C-MAPSS 26-col / Synthetic 40-Unit Generator)
        │
        ▼
DuckDB / SQLite Window Feature Pipeline (PARTITION BY unit_id)
  • Causal unit-isolated missing sensor imputation
  • Rolling mean (5), rolling std (5), lag-1 deltas
  • Strict unit_id group split (70% train / 15% val / 15% test)
        │
        ├───────────────────────────────────────────┐
        ▼                                           ▼
ML Modeling & Cost Optimizer               Drift Monitor
  • Ridge / LogReg Baseline                  • Population Stability Index (PSI)
  • HistGradientBoosting (RUL + 30d Clf)     • Two-sample KS-test
  • Val-frozen Asymmetric Cost Threshold     • OK / WARNING / DRIFT_ALERT
        │                                           │
        └──────────────────┬────────────────────────┘
                           ▼
             Hybrid SOP-RAG (BM25 + TF-IDF)
               • 10 Maintenance SOPs (docs/sops/)
               • Mandatory [source_file#section] citations
                           │
                           ▼
             FastAPI Service (/health, /predict, /monitor/drift)
```

## Benchmark Results (40-Engine Offline Dataset)

Dataset: 8,912 cycles across 40 engines (28 train / 6 val / 6 test, 66 SQL-engineered features, RUL capped at 125 cycles).

### 1. RUL Regression & 30-Cycle Failure Classification (Test Set)

| Model | RMSE ↓ | MAE ↓ | NASA Score (Mean) ↓ | PR-AUC ↑ | ROC-AUC ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (`Ridge` / `LogisticRegression`) | 15.01 | 11.25 | 3.48 | 0.9423 | 0.9892 |
| `HistGradientBoosting` | **14.48** | **9.82** | **3.43** | **0.9534** | **0.9905** |

### 2. Asymmetric Cost Threshold Trade-Off (`FN = $50,000`, `FP = $1,000`)

Threshold `0.01` was selected strictly on the validation set and frozen for test evaluation:

| Split / Policy | Threshold | TP | FP | FN | TN | Total Cost | Savings vs. `0.50` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Test — Naive | `0.50` | 175 | 53 | 11 | 1,176 | `$603,000` | — |
| Test — Cost-Optimal | **`0.01`** | **180** | **125** | **6** | **1,104** | **`$425,000`** | **`$178,000` (29.52%)** |

Validation trade-off curve (sampled thresholds):

| Threshold | TP | FP | FN | TN | Total Cost |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.05` | 169 | 63 | 17 | 1,038 | `$913,000` |
| `0.10` | 166 | 45 | 20 | 1,056 | `$1,045,000` |
| `0.20` | 162 | 38 | 24 | 1,063 | `$1,238,000` |
| `0.30` | 160 | 35 | 26 | 1,066 | `$1,335,000` |
| `0.50` | 159 | 27 | 27 | 1,074 | `$1,377,000` |
| `0.70` | 155 | 19 | 31 | 1,082 | `$1,569,000` |

### 3. SOP-RAG Evaluation (15 Labeled Incident Queries)

- **Recall@3**: `1.00` (target `>= 0.80`)
- **MRR**: `1.00`
- **Citation Grounding Rate**: `1.00` (every returned chunk carries a verified `[source_file#section]` citation)

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Train models, optimize cost threshold, and write reports/evaluation_summary.json
python -m src.modeling

# 2. Run 15-query SOP-RAG evaluation
python -m eval.rag_eval

# 3. Run full test suite
pytest tests/ -v

# 4. Start FastAPI service
uvicorn api.server:app --host 0.0.0.0 --port 8000
```

## Honest Failure Modes & Limitations

1. **Unseen Operating Regimes (FD002/FD004)**: The current feature pipeline assumes single-regime operating conditions (FD001-style). Multi-altitude/multi-Mach regimes require operating-condition normalization or clustering before computing sensor residuals.
2. **Low-Threshold Inspection Volume**: With `FN:FP = 50:1`, uncalibrated GBDT probabilities push the cost-optimal threshold to `0.01`, increasing false alarms (`125` vs `53` on test). Adding isotonic calibration on a held-out calibration fold would smooth probability estimates.
3. **Lexical-Dominated RAG on Novel Phrasing**: Without an external dense embedding model plugged into `DenseEmbedder`, the offline BM25 + TF-IDF retriever relies on domain terminology and sensor IDs; synonyms not present in the SOP corpus can reduce recall.
4. **Short Input Windows at Inference**: `/api/v1/predict` computes 5-cycle rolling statistics; if a caller sends only 1 cycle, rolling std defaults to `0.0` and lag-1 deltas are `0.0`, which can under-estimate transient instability.

## Architecture Decision Records
- [ADR 001: Group-Based Anti-Leakage Splitting and Asymmetric Cost Thresholding](docs/adr/001-anti-leakage-and-cost-thresholding.md)

