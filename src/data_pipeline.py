"""Data loading, SQL rolling feature engineering (DuckDB/SQLite), and group splitting."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from src.generate_cmapss_sample import ALL_COLS, OP_COLS, SENSOR_COLS

logger = logging.getLogger(__name__)

# Informative sensors in NASA C-MAPSS FD001 (excluding near-constant channels)
KEY_SENSORS = [
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_17",
    "sensor_20",
    "sensor_21",
]


def load_cmapss_file(path: str | Path) -> pd.DataFrame:
    """Load a 26-column space-separated NASA C-MAPSS .txt file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"C-MAPSS file not found: {file_path}")

    df = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        na_values=["nan", "NaN", "NA", ""],
    )
    if df.shape[1] < 26:
        raise ValueError(f"Expected at least 26 columns, got {df.shape[1]}")
    df = df.iloc[:, :26].copy()
    df.columns = ALL_COLS
    df["unit_id"] = df["unit_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)


def compute_rul_targets(
    df: pd.DataFrame,
    max_rul: int = 125,
    failure_horizon: int = 30,
) -> pd.DataFrame:
    """Compute piecewise-capped RUL and binary failure_within_30 targets."""
    out = df.copy()
    max_cycle = out.groupby("unit_id")["cycle"].transform("max")
    raw_rul = max_cycle - out["cycle"]
    out["rul"] = raw_rul.clip(upper=max_rul).astype(float)
    out["failure_within_30"] = (raw_rul <= failure_horizon).astype(int)
    return out


def handle_missing_sensors(
    df: pd.DataFrame,
    sensor_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Impute missing sensor readings causally within each unit_id."""
    cols = sensor_cols or SENSOR_COLS
    out = df.sort_values(["unit_id", "cycle"]).copy()
    grouped = out.groupby("unit_id", sort=False)
    for col in cols:
        if col in out.columns:
            out[col] = grouped[col].ffill()
            # Leading NaNs at cycle 1 fallback to within-unit bfill then 0.0
            out[col] = out.groupby("unit_id", sort=False)[col].bfill().fillna(0.0)
    return out.reset_index(drop=True)


def _build_duckdb_sql(sensors: list[str], window: int) -> str:
    preceding = window - 1
    exprs = ["*"]
    for s in sensors:
        exprs.append(
            f"AVG({s}) OVER (PARTITION BY unit_id ORDER BY cycle "
            f"ROWS BETWEEN {preceding} PRECEDING AND CURRENT ROW) AS {s}_roll_mean_{window}"
        )
        exprs.append(
            f"COALESCE(STDDEV_SAMP({s}) OVER (PARTITION BY unit_id ORDER BY cycle "
            f"ROWS BETWEEN {preceding} PRECEDING AND CURRENT ROW), 0.0) AS {s}_roll_std_{window}"
        )
        exprs.append(
            f"COALESCE({s} - LAG({s}, 1) OVER (PARTITION BY unit_id ORDER BY cycle), 0.0) "
            f"AS {s}_lag1_diff"
        )
    return f"SELECT {', '.join(exprs)} FROM telemetry ORDER BY unit_id, cycle"


def _build_sqlite_sql(sensors: list[str], window: int) -> str:
    preceding = window - 1
    exprs = ["*"]
    for s in sensors:
        w = (
            f"OVER (PARTITION BY unit_id ORDER BY cycle "
            f"ROWS BETWEEN {preceding} PRECEDING AND CURRENT ROW)"
        )
        exprs.append(f"AVG({s}) {w} AS {s}_roll_mean_{window}")
        # SQLite lacks STDDEV_SAMP natively; compute population std via E[X^2] - (E[X])^2
        exprs.append(
            f"SQRT(MAX(0.0, AVG({s} * {s}) {w} - (AVG({s}) {w}) * (AVG({s}) {w}))) "
            f"AS {s}_roll_std_{window}"
        )
        exprs.append(
            f"COALESCE({s} - LAG({s}, 1) OVER (PARTITION BY unit_id ORDER BY cycle), 0.0) "
            f"AS {s}_lag1_diff"
        )
    return f"SELECT {', '.join(exprs)} FROM telemetry ORDER BY unit_id, cycle"


def engineer_sql_features(
    df: pd.DataFrame,
    sensors: list[str] | None = None,
    window: int = 5,
    use_duckdb: bool = True,
) -> pd.DataFrame:
    """Compute rolling mean, rolling std, and lag-1 deltas via SQL window functions.

    Uses DuckDB when available, falling back cleanly to SQLite.
    """
    target_sensors = sensors or KEY_SENSORS
    clean_df = handle_missing_sensors(df, target_sensors)

    if use_duckdb:
        try:
            import duckdb

            con = duckdb.connect(database=":memory:")
            con.register("telemetry", clean_df)
            query = _build_duckdb_sql(target_sensors, window)
            result = con.execute(query).df()
            con.close()
            return result
        except ImportError:
            logger.warning("DuckDB not installed; falling back to SQLite for SQL features.")

    con_sq = sqlite3.connect(":memory:")
    clean_df.to_sql("telemetry", con_sq, index=False, if_exists="replace")
    query = _build_sqlite_sql(target_sensors, window)
    result = pd.read_sql_query(query, con_sq)
    con_sq.close()
    return result


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return numeric model feature columns (excluding IDs and targets)."""
    excluded = {"unit_id", "cycle", "rul", "failure_within_30"}
    return [c for c in df.columns if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]


def group_split_by_unit(
    df: pd.DataFrame,
    train_size: float = 0.70,
    val_size: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame into train/val/test strictly grouped by unit_id (zero leakage)."""
    if train_size + val_size >= 1.0:
        raise ValueError("train_size + val_size must be < 1.0")

    units = np.array(sorted(df["unit_id"].unique()))
    if len(units) < 3:
        raise ValueError("Need at least 3 distinct unit_ids for train/val/test split.")

    rng = np.random.default_rng(random_state)
    shuffled = rng.permutation(units)

    n_train = max(1, int(round(len(units) * train_size)))
    n_val = max(1, int(round(len(units) * val_size)))
    if n_train + n_val >= len(units):
        n_train = len(units) - 2
        n_val = 1

    train_units = set(shuffled[:n_train].tolist())
    val_units = set(shuffled[n_train : n_train + n_val].tolist())
    test_units = set(shuffled[n_train + n_val :].tolist())

    assert train_units.isdisjoint(val_units)
    assert train_units.isdisjoint(test_units)
    assert val_units.isdisjoint(test_units)

    train_df = df[df["unit_id"].isin(train_units)].reset_index(drop=True)
    val_df = df[df["unit_id"].isin(val_units)].reset_index(drop=True)
    test_df = df[df["unit_id"].isin(test_units)].reset_index(drop=True)
    return train_df, val_df, test_df


def prepare_pipeline(
    data_path: str | Path | None = None,
    n_units: int = 40,
    seed: int = 42,
    window: int = 5,
) -> dict[str, object]:
    """End-to-end data preparation: load/generate, RUL targets, SQL features, group split."""
    from src.generate_cmapss_sample import generate_cmapss_dataset, save_cmapss_txt

    if data_path is not None and Path(data_path).exists():
        raw_df = load_cmapss_file(data_path)
    else:
        raw_df = generate_cmapss_dataset(n_units=n_units, seed=seed)
        if data_path is not None:
            save_cmapss_txt(raw_df, data_path)

    labeled_df = compute_rul_targets(raw_df, max_rul=125, failure_horizon=30)
    feat_df = engineer_sql_features(labeled_df, sensors=KEY_SENSORS, window=window)
    train_df, val_df, test_df = group_split_by_unit(feat_df, random_state=seed)
    feature_cols = get_feature_columns(feat_df)

    return {
        "raw_df": raw_df,
        "full_df": feat_df,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "feature_cols": feature_cols,
        "op_cols": OP_COLS,
    }

