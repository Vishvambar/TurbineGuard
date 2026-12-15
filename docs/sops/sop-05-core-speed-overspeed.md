# SOP-05: Core Speed Overspeed and N2 Governor Drift (sensor_9 / Nc, sensor_14 / NRc)

## Scope and Triggers
Triggered when `sensor_9` (physical core speed Nc) or `sensor_14` (corrected core speed NRc) drifts upward, indicating high-pressure spool governor offset or turbine efficiency loss.

## Diagnostic Checks
1. Inspect FADEC / EEC N2 overspeed governor channel A and B fault history.
2. Check Variable Stator Vane (VSV) actuator tracking error against commanded schedule.
3. Verify N2 speed sensor gear-tooth pickup and oil-seal integrity in the accessory gearbox.

## Recommended Corrective Actions
- Recalibrate VSV feedback LVDT and verify full-stroke hydraulic actuation.
- Perform FADEC fuel schedule trim check during ground high-power run.
- Ground aircraft and schedule HPT module inspection if Nc exceeds redline margin.

