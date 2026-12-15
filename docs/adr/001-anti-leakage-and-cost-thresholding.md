# ADR 001: Group-Based Anti-Leakage Splitting and Asymmetric Cost Thresholding

## Status
Accepted

## Context
Turbofan engine telemetry (NASA C-MAPSS format) consists of sequential run-to-failure trajectories grouped by `unit_id`. Two common pitfalls in industrial predictive maintenance pipelines are:

1. **Temporal & Entity Data Leakage**: Random row-level train/test splitting places adjacent cycles of the same engine (`unit_id`) in both train and test sets. Because rolling features and sensor trajectories are strongly autocorrelated, random splits inflate offline accuracy and fail on unseen engines. Similarly, global forward/backward-fill of missing sensors leaks across engine boundaries.
2. **Symmetric Decision Thresholds**: Standard classifiers default to a `0.50` probability threshold, implicitly assuming equal false-positive and false-negative costs. In turbine maintenance, a missed impending failure (`FN = $50,000`) is 50x more expensive than an unnecessary inspection (`FP = $1,000`).

## Decisions
1. **Strict `unit_id` Group Splitting**: `src/data_pipeline.py` (`group_split_by_unit`) partitions unique `unit_id` values into disjoint train (70%), validation (15%), and test (15%) sets, asserting zero unit overlap. Missing-sensor imputation (`handle_missing_sensors`) operates strictly within each `unit_id` partition.
2. **SQL Window Feature Engineering**: Rolling mean, rolling standard deviation, and lag-1 deltas are computed via DuckDB (with SQLite fallback) using `PARTITION BY unit_id ORDER BY cycle ROWS BETWEEN 4 PRECEDING AND CURRENT ROW`, guaranteeing causal, unit-isolated feature computation.
3. **Validation-Only Asymmetric Cost Thresholding**: `src/cost_optimizer.py` (`optimize_cost_threshold`) searches probability thresholds on the **validation** split to minimize `50,000 * FN + 1,000 * FP`. The resulting optimal threshold (`0.01` on the 40-engine benchmark) is frozen and evaluated on the held-out **test** split, avoiding threshold overfitting.

## Consequences
- Offline test metrics reflect true generalization to unseen engines.
- On the 40-engine benchmark, freezing the validation-optimal threshold (`0.01`) reduces test-set expected maintenance cost from `$603,000` (naive `0.50`) to `$425,000` — a `$178,000` (`29.52%`) cost reduction, cutting missed failures from 11 to 6 at the cost of 72 additional inspections.
- Trade-off: Very low thresholds increase inspection volume when class probabilities are uncalibrated; probability calibration (e.g., isotonic/Platt scaling) is a natural next step for larger fleets.

