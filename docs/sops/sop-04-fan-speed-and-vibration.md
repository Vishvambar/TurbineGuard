# SOP-04: Fan Speed Anomaly and Rotor Vibration (sensor_8 / Nf, sensor_13 / NRf)

## Scope and Triggers
Triggered when `sensor_8` (physical fan speed Nf) or `sensor_13` (corrected fan speed NRf) exhibits abnormal positive drift, speed hunting, or high rolling standard deviation.

## Diagnostic Checks
1. Inspect N1 monopole speed probe air gap and harness shielding for intermittent signal dropout.
2. Review broadband and 1N fan vibration spectrum for rotor imbalance or bird-strike/FOD nicking.
3. Check fan blade mid-span shrouds and dovetail lubrication condition.

## Recommended Corrective Actions
- Perform dynamic fan trim balance using OEM vibration analyzer.
- Clean and re-gap N1 speed sensor; replace probe if signal-to-noise ratio is below spec.
- Inspect and blend minor leading-edge FOD nicks within structural limits, or replace damaged fan blades.

