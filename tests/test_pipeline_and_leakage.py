"""Tests for C-MAPSS data pipeline, SQL rolling features, missing sensors, and zero leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_pipeline import (
    KEY_SENSORS,
    compute_rul_targets,
    engineer_sql_features,
    group_split_by_unit,
    handle_missing_sensors,
    load_cmapss_file,
)
from src.generate_cmapss_sample import generate_cmapss_dataset, save_cmapss_txt


def test_synthetic_generator_and_loader_roundtrip(tmp_path):
    df = generate_cmapss_dataset(n_units=8, min_cycles=60, max_cycles=90, missing_rate=0.05, seed=7)
    assert df.shape[1] == 26
    assert df["unit_id"].nunique() == 8
    assert df[KEY_SENSORS].isna().sum().sum() > 0

    txt_path = save_cmapss_txt(df, tmp_path / "sample.txt")
    loaded = load_cmapss_file(txt_path)
    assert loaded.shape == df.shape
    assert list(loaded.columns) == list(df.columns)


def test_sql_feature_engineering_duckdb_and_sqlite_parity():
    df = generate_cmapss_dataset(n_units=5, min_cycles=40, max_cycles=60, missing_rate=0.03, seed=11)
    df = compute_rul_targets(df, max_rul=125, failure_horizon=30)

    duck_df = engineer_sql_features(df, sensors=["sensor_2", "sensor_4"], window=5, use_duckdb=True)
    sqlite_df = engineer_sql_features(df, sensors=["sensor_2", "sensor_4"], window=5, use_duckdb=False)

    for col in ["sensor_2_roll_mean_5", "sensor_4_roll_mean_5", "sensor_4_lag1_diff"]:
        assert col in duck_df.columns
        assert col in sqlite_df.columns
        assert not duck_df[col].isna().any()
        assert np.allclose(duck_df[col].to_numpy(), sqlite_df[col].to_numpy(), atol=1e-5)


def test_missing_sensor_imputation_is_unit_isolated():
    df = pd.DataFrame(
        {
            "unit_id": [1, 1, 2, 2],
            "cycle": [1, 2, 1, 2],
            "sensor_2": [640.0, np.nan, np.nan, 650.0],
        }
    )
    imputed = handle_missing_sensors(df, sensor_cols=["sensor_2"])
    # Unit 1 cycle 2 must forward-fill from unit 1 cycle 1 (640.0), never bleed into unit 2
    assert imputed.loc[(imputed["unit_id"] == 1) & (imputed["cycle"] == 2), "sensor_2"].iloc[0] == 640.0
    # Unit 2 cycle 1 must backfill from unit 2 cycle 2 (650.0), never from unit 1
    assert imputed.loc[(imputed["unit_id"] == 2) & (imputed["cycle"] == 1), "sensor_2"].iloc[0] == 650.0


def test_group_split_zero_unit_overlap():
    df = generate_cmapss_dataset(n_units=20, min_cycles=50, max_cycles=80, seed=99)
    train_df, val_df, test_df = group_split_by_unit(df, train_size=0.7, val_size=0.15, random_state=99)

    train_units = set(train_df["unit_id"].unique())
    val_units = set(val_df["unit_id"].unique())
    test_units = set(test_df["unit_id"].unique())

    assert train_units.isdisjoint(val_units)
    assert train_units.isdisjoint(test_units)
    assert val_units.isdisjoint(test_units)
    assert len(train_units | val_units | test_units) == 20

