# SOP-06: HPC Static Pressure Surge Margin Loss (sensor_11 / Ps30)

## Scope and Triggers
Triggered when `sensor_11` (static pressure at HPC outlet Ps30) rises abnormally or oscillates, signaling reduced compressor stall/surge margin.

## Diagnostic Checks
1. Inspect High-Pressure Compressor (HPC) bleed valves (2.5 and 2.9 stage) for stuck-closed failure.
2. Check Ps30 static pressure tap and burner case sense line for carbon fouling.
3. Review transient acceleration logs for compressor stall pops or surge events.

## Recommended Corrective Actions
- Exercise and test HPC handling bleed valves; replace sticking solenoid or actuator.
- Clear Ps30 sense port and perform leak check on pneumatic lines to EEC.
- Restrict high-altitude rapid throttle transients until surge margin verification pass is completed.

