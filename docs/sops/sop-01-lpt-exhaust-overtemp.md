# SOP-01: LPT Exhaust Gas Overtemperature (sensor_4 / T50)

## Scope and Triggers
Applies when `sensor_4` (LPT outlet temperature T50) exceeds baseline by >15 degR, shows sustained positive lag-1 drift, or triggers a `DRIFT_ALERT` alongside elevated 30-cycle failure probability.

## Diagnostic Checks
1. Inspect borescope port access for Low-Pressure Turbine (LPT) stage 1-3 nozzle guide vanes for thermal cracking or sulfidation.
2. Cross-check `sensor_4` against `sensor_17` (bleed enthalpy) and `sensor_12` (fuel-to-Ps30 ratio) to rule out thermocouple calibration bias.
3. Review exhaust gas temperature (EGT) margin trend over the last 20 cycles.

## Recommended Corrective Actions
- Perform immediate borescope inspection of LPT hot section before next dispatch.
- Replace degraded T50 thermocouple harness if cross-check shows single-probe divergence >10 degR.
- Schedule hot-section module swap if EGT margin is below 12 degR or blade tip oxidation is confirmed.

