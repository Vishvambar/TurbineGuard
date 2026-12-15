"""Deterministic synthetic NASA C-MAPSS FD001-like dataset generator.

Generates 40-engine run-to-failure turbofan degradation trajectories in the
exact 26-column C-MAPSS format (unit_id, cycle, 3 operational settings,
21 sensors) with realistic noise, exponential wear, and ~1% missing readings.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

INDEX_COLS = ["unit_id", "cycle"]
OP_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLS = INDEX_COLS + OP_COLS + SENSOR_COLS

# Baseline nominal values and degradation directions inspired by NASA C-MAPSS FD001.
# Positive direction means sensor increases as engine degrades; negative means it decreases.
SENSOR_SPECS: dict[str, tuple[float, float, float]] = {
    # sensor_name: (baseline_mean, noise_std, degradation_delta_at_eol)
    "sensor_1": (518.67, 0.01, 0.0),
    "sensor_2": (642.15, 0.35, 1.85),   # LPC outlet temp (T24) - rises
    "sensor_3": (1589.50, 3.20, 18.50), # HPC outlet temp (T30) - rises
    "sensor_4": (1400.20, 4.10, 26.00), # LPT outlet temp (T50) - rises
    "sensor_5": (14.62, 0.005, 0.0),
    "sensor_6": (21.61, 0.005, 0.0),
    "sensor_7": (554.10, 0.45, -2.90),  # HPC outlet total pressure (P30) - drops
    "sensor_8": (2388.05, 0.04, 0.45),  # Physical fan speed (Nf) - rises
    "sensor_9": (9055.00, 7.50, 42.00), # Physical core speed (Nc) - rises
    "sensor_10": (1.30, 0.002, 0.0),
    "sensor_11": (47.35, 0.12, 1.15),   # Static pressure at HPC outlet (Ps30) - rises
    "sensor_12": (521.80, 0.35, -2.40), # Ratio of fuel flow to Ps30 (phi) - drops
    "sensor_13": (2388.06, 0.04, 0.42), # Corrected fan speed (NRf) - rises
    "sensor_14": (8135.00, 6.00, 32.00),# Corrected core speed (NRc) - rises
    "sensor_15": (8.42, 0.02, 0.14),    # Bypass ratio (BPR) - rises
    "sensor_16": (0.03, 0.001, 0.0),
    "sensor_17": (392.00, 1.20, 6.50),  # Bleed enthalpy - rises
    "sensor_18": (2388.00, 0.01, 0.0),
    "sensor_19": (100.00, 0.01, 0.0),
    "sensor_20": (38.95, 0.09, -0.65),  # HPT coolant bleed (W31) - drops
    "sensor_21": (23.38, 0.06, -0.40),  # LPT coolant bleed (W32) - drops
}


def generate_cmapss_dataset(
    n_units: int = 40,
    min_cycles: int = 140,
    max_cycles: int = 300,
    missing_rate: float = 0.01,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic synthetic C-MAPSS run-to-failure dataset."""
    rng = np.random.default_rng(seed)
    rows: list[pd.DataFrame] = []

    for unit_id in range(1, n_units + 1):
        n_cycles = int(rng.integers(min_cycles, max_cycles + 1))
        cycles = np.arange(1, n_cycles + 1, dtype=int)
        progress = cycles / float(n_cycles)

        # Exponential + mild linear wear curve normalized to [0, 1] at EOL
        alpha = rng.uniform(2.5, 4.2)
        wear = (np.exp(alpha * progress) - 1.0) / (np.exp(alpha) - 1.0)

        unit_data: dict[str, np.ndarray] = {
            "unit_id": np.full(n_cycles, unit_id, dtype=int),
            "cycle": cycles,
            "op_setting_1": rng.normal(0.0, 0.002, size=n_cycles),
            "op_setting_2": rng.normal(0.0, 0.0003, size=n_cycles),
            "op_setting_3": np.full(n_cycles, 100.0, dtype=float),
        }

        for sensor, (base, noise_std, delta_eol) in SENSOR_SPECS.items():
            # Unit-specific manufacturing offset
            unit_offset = rng.normal(0.0, noise_std * 0.8)
            signal = base + unit_offset + delta_eol * wear
            noise = rng.normal(0.0, noise_std, size=n_cycles)
            values = (signal + noise).astype(float)

            # Inject realistic missing sensor readings on non-constant sensors
            if missing_rate > 0 and delta_eol != 0.0:
                mask = rng.random(n_cycles) < missing_rate
                values[mask] = np.nan

            unit_data[sensor] = values

        rows.append(pd.DataFrame(unit_data))

    df = pd.concat(rows, ignore_index=True)
    return df[ALL_COLS]


def save_cmapss_txt(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Save DataFrame in 26-column space-separated C-MAPSS .txt format."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df[ALL_COLS].to_csv(
        path,
        sep=" ",
        index=False,
        header=False,
        na_rep="nan",
        float_format="%.4f",
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic C-MAPSS dataset.")
    parser.add_argument("--n-units", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=str,
        default="data/sample_cmapss_40.txt",
        help="Output path for generated C-MAPSS file.",
    )
    args = parser.parse_args()

    df = generate_cmapss_dataset(n_units=args.n_units, seed=args.seed)
    out = save_cmapss_txt(df, args.output)
    print(f"Generated {len(df)} rows across {args.n_units} units -> {out}")


if __name__ == "__main__":
    main()

