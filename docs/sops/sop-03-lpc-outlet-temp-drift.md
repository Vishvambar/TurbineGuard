# SOP-03: LPC Outlet Temperature Drift (sensor_2 / T24)

## Scope and Triggers
Triggered when `sensor_2` (LPC outlet temperature T24) drifts upward or shows elevated rolling variance (`sensor_2_roll_std_5`) during steady-state cruise.

## Diagnostic Checks
1. Inspect Low-Pressure Compressor (LPC) booster bleed valve (VBV) schedule and actuator position feedback.
2. Check Variable Inlet Guide Vane (VIGV) rigging and linkage backlash.
3. Verify T24 RTD resistance and connector integrity at the fan case junction box.

## Recommended Corrective Actions
- Re-rig VIGV actuator linkage and recalibrate LVDT feedback sensor.
- Flush and test VBV hydraulic/pneumatic servo valve for sticking.
- Perform booster stage water rinse if foreign object or dust accumulation is observed.

