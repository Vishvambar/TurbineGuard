# SOP-07: Fuel Flow Ratio Anomaly and Nozzle Coking (sensor_12 / phi)

## Scope and Triggers
Triggered when `sensor_12` (ratio of fuel flow to Ps30, phi) drops below nominal baseline, indicating fuel metering drift or injector coking.

## Diagnostic Checks
1. Inspect Hydro-Mechanical Unit (HMU) fuel metering valve LVDT and torque motor current.
2. Check fuel filter differential pressure (delta-P) bypass indicator.
3. Perform fuel nozzle flow-divider pressure test to detect coked or partially plugged injectors.

## Recommended Corrective Actions
- Replace main fuel filter element and sample fuel tank for microbial or particulate contamination.
- Remove and ultrasonically clean or replace coked combustor fuel nozzles.
- Replace HMU if metering valve hysteresis exceeds 1.5% of commanded flow.

