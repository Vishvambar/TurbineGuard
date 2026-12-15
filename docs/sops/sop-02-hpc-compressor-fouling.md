# SOP-02: HPC Compressor Fouling and Pressure Drop (sensor_3 / T30, sensor_7 / P30)

## Scope and Triggers
Triggered when `sensor_7` (HPC outlet total pressure P30) drops below baseline while `sensor_3` (HPC outlet temperature T30) rises, indicating reduced compressor efficiency and fouling.

## Diagnostic Checks
1. Verify P30 sense line for moisture traps, blockage, or pneumatic fitting leaks.
2. Evaluate compressor adiabatic efficiency delta using T30 (`sensor_3`) and P30 (`sensor_7`) trends over the last 10 cycles.
3. Inspect inlet guide vanes (IGV) and stage 1-4 blades for salt, oil, or particulate buildup.

## Recommended Corrective Actions
- Execute an on-wing demineralized water compressor wash per OEM maintenance manual.
- Clean or replace P30 transducer filter and re-zero pressure transmitter.
- If P30 recovery after wash is <60%, schedule borescope inspection for HPC blade erosion or tip rub.

