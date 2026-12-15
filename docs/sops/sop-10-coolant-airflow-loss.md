# SOP-10: HPT and LPT Coolant Bleed Airflow Loss (sensor_20 / W31, sensor_21 / W32)

## Scope and Triggers
Triggered when `sensor_20` (HPT coolant bleed W31) or `sensor_21` (LPT coolant bleed W32) drops below baseline, risking turbine blade thermal distress.

## Diagnostic Checks
1. Inspect active clearance control (ACC) / turbine cooling air (TCA) modulation valve and manifold.
2. Check internal cooling air orifices and turbine case thermal blankets for blockage or burn-through.
3. Correlate W31/W32 drop with `sensor_4` (T50) rise to assess immediate thermal overload risk.

## Recommended Corrective Actions
- Clean or replace sticking TCA modulation valve and verify EEC command signal.
- Perform immediate borescope inspection of HPT/LPT blade cooling holes for ash or debris blockage.
- Do not dispatch engine if W31 or W32 drops >5% below baseline alongside T50 overtemperature.

