"""Unit tests for Stage 3 (Module 3): Data Cleaning & Exploratory Data Analysis."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.eda import (
    CLEANED_CSV_PATH,
    CLEANED_PARQUET_PATH,
    EDA_REPORT_JSON_PATH,
    FIGURES_DIR,
    NON_NEGATIVE_FLOW_COLS,
    clean_network_dataset,
    get_feature_columns,
)


def test_clean_network_dataset_handles_inf_nan_negatives_and_duplicates() -> None:
    """Unit test verifying synthetic NaN, Inf, negative duration, and duplicate removal."""
    synthetic = pd.DataFrame(
        {
            "Flow Duration": [100, 200, -50, 100, 500],
            "Flow Bytes/s": [1000.0, np.inf, 500.0, 1000.0, np.nan],
            "Flow Packets/s": [10.0, 20.0, -5.0, 10.0, 50.0],
            "Fwd Header Length": [40, 40, 40, 40, 40],
            "Bwd Header Length": [40, 40, 40, 40, 40],
            "Init Fwd Win Bytes": [8192, -1, 8192, 8192, -1],  # -1 is valid UDP sentinel!
            "Label": ["Benign", "DoS Hulk", "Benign", "Benign", "PortScan"],
            "Attack_Category": ["BENIGN", "DoS", "BENIGN", "BENIGN", "PortScan"],
            "Is_Attack": np.array([0, 1, 0, 0, 1], dtype=np.int8),
        }
    )
    feat_cols = get_feature_columns(synthetic)
    cleaned, summary = clean_network_dataset(synthetic, feat_cols)

    # Row 2 had negative Flow Duration/Packets/s -> removed (1 invalid row)
    # Row 3 duplicated Row 0 -> removed (1 duplicate row)
    # Row 1 had +Inf and Row 4 had NaN -> median-imputed
    assert summary["missing_values_before"] == 1
    assert summary["infinite_values_before"] == 1
    assert summary["invalid_negative_rows_removed"] == 1
    assert summary["duplicate_rows_removed"] == 1
    assert len(cleaned) == 3
    assert summary["remaining_missing_values"] == 0
    assert summary["remaining_infinite_values"] == 0
    # Valid -1 UDP TCP-window sentinel must still be preserved
    assert (-1 in cleaned["Init Fwd Win Bytes"].values)


def test_stage3_artifacts_and_cleaned_dataset_quality() -> None:
    """Verify Stage 3 cleaned Parquet, CSV, JSON report, and all 5 EDA charts exist and are valid."""
    assert CLEANED_PARQUET_PATH.exists(), "Run `python -m src.eda` first"
    assert CLEANED_CSV_PATH.exists(), "Cleaned CSV missing"
    assert EDA_REPORT_JSON_PATH.exists(), "EDA JSON report missing"

    expected_plots = [
        "01_traffic_distribution.png",
        "02_flow_duration_distribution.png",
        "03_fwd_vs_bwd_packets.png",
        "04_flow_bytes_per_sec.png",
        "05_feature_correlation_heatmap.png",
    ]
    for plot_name in expected_plots:
        plot_path = FIGURES_DIR / plot_name
        assert plot_path.exists() and plot_path.stat().st_size > 10_000, (
            f"Missing or empty plot: {plot_path}"
        )

    df = pd.read_parquet(CLEANED_PARQUET_PATH)
    feat_cols = get_feature_columns(df)

    # Zero NaNs, zero Infs, zero physically impossible negatives, zero feature+label duplicates
    assert df[feat_cols].isnull().sum().sum() == 0
    assert np.isinf(df[feat_cols]).sum().sum() == 0
    assert not (df[NON_NEGATIVE_FLOW_COLS] < 0).any().any()
    assert df.duplicated(subset=feat_cols + ["Label"]).sum() == 0

    # Rare attacks must still be preserved in cleaned dataset
    report = json.loads(EDA_REPORT_JSON_PATH.read_text(encoding="utf-8"))
    assert report["cleaned_category_counts"]["Infiltration"] > 0
    assert len(report["feature_analysis"]["zero_variance_columns"]) == 8
