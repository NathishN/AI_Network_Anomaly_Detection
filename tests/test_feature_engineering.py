"""Unit tests for Stage 4 feature inspection and the leakage-safe pipeline."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.config import MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from src.feature_engineering import (
    collection_day,
    prepare_learning_frame,
    select_redundant_features,
)
from src.feature_pipeline import fit_transform_features, run_day_split, run_random_split


def test_select_redundant_features_drops_the_later_duplicate() -> None:
    frame = pd.DataFrame(
        {
            "Total Fwd Packets": [1.0, 2.0, 3.0, 4.0],
            "Subflow Fwd Packets": [1.0, 2.0, 3.0, 4.0],
            "Flow Duration": [10.0, 20.0, 5.0, 8.0],
        }
    )
    assert select_redundant_features(frame, threshold=0.95) == ["Subflow Fwd Packets"]


def test_binary_target_uses_canonical_category_and_drops_leakage_columns() -> None:
    frame = pd.DataFrame(
        {
            "Flow Duration": [1.0, 2.0, 3.0, 4.0],
            "Label": ["Benign", "Benign", "DoS Hulk", "PortScan"],
            "Attack_Category": ["BENIGN", "BENIGN", "DoS", "PortScan"],
            "Is_Attack": np.array([0, 0, 1, 1], dtype=np.int8),
            "Source_File": ["Benign-Monday-no-metadata.parquet"] * 4,
            "Bwd PSH Flags": [0, 0, 0, 0],
            "Protocol": [6, 17, 6, 0],
        }
    )
    prepared = prepare_learning_frame(frame)

    assert prepared["y_binary"].tolist() == [0, 0, 1, 1]
    assert prepared["y_multiclass"].tolist() == ["BENIGN", "BENIGN", "DoS", "PortScan"]
    for leaked in ("Label", "Attack_Category", "Is_Attack", "Source_File", "Bwd PSH Flags"):
        assert leaked not in prepared["X"].columns
    assert prepared["identifiers_removed"] == []
    assert "Flow ID" in prepared["identifiers_absent"]
    assert "Destination Port" in prepared["port_columns_absent"]
    assert collection_day(frame["Source_File"].iloc[0]) == "Monday"


def test_named_constant_is_kept_when_the_column_varies() -> None:
    frame = pd.DataFrame(
        {
            "Flow Duration": [1.0, 2.0, 3.0, 4.0],
            "Attack_Category": ["BENIGN", "BENIGN", "DoS", "DoS"],
            "Bwd PSH Flags": [0, 1, 0, 1],
        }
    )
    prepared = prepare_learning_frame(frame)
    assert "Bwd PSH Flags" in prepared["X"].columns
    assert "Bwd PSH Flags" in prepared["constant_features_not_actually_constant"]


def test_preprocessing_fits_on_training_rows_and_preserves_window_sentinel() -> None:
    train = pd.DataFrame(
        {
            "Flow Duration": [1.0, 2.0, 3.0, 4.0, 5.0],
            "Copy": [1.0, 2.0, 3.0, 4.0, 5.0],
            "Bwd PSH Flags": [0, 0, 0, 0, 0],
            "Init Fwd Win Bytes": [-1.0, 100.0, -1.0, 200.0, -1.0],
            "Protocol": [6, 6, 17, 17, 6],
        }
    )
    test = pd.DataFrame(
        {
            "Flow Duration": [1000.0, 2000.0],
            "Copy": [7.0, -3.0],
            "Bwd PSH Flags": [0, 1],
            "Init Fwd Win Bytes": [-1.0, 50.0],
            "Protocol": [0, 6],
        }
    )
    transformed = fit_transform_features(train, test, threshold=0.95)

    assert transformed["redundant_features"] == ["Copy"]
    assert "Bwd PSH Flags" in transformed["zero_variance_removed"]
    assert "Copy" not in transformed["selected_features"]
    assert "Bwd PSH Flags" not in transformed["selected_features"]
    assert transformed["protocol_values_in_test_not_in_train"] == [0]
    assert transformed["X_train_scaled"].shape == transformed["X_train_unscaled"].shape
    assert transformed["X_train_scaled"].shape[1] == transformed["X_test_scaled"].shape[1]

    duration_index = transformed["selected_features"].index("Flow Duration")
    sentinel_index = transformed["selected_features"].index("Init Fwd Win Bytes")
    assert transformed["scaler"].center_[duration_index] == pytest.approx(3.0)
    combined_median = float(np.median(np.concatenate([train["Flow Duration"], test["Flow Duration"]])))
    assert transformed["scaler"].center_[duration_index] != pytest.approx(combined_median)
    assert -1.0 in transformed["X_train_unscaled"][:, sentinel_index]
    assert -1.0 in transformed["X_test_unscaled"][:, sentinel_index]

    protocol_6 = transformed["selected_features"].index("Protocol_6")
    protocol_17 = transformed["selected_features"].index("Protocol_17")
    assert transformed["X_test_unscaled"][0, protocol_6] == 0
    assert transformed["X_test_unscaled"][0, protocol_17] == 0
    assert transformed["X_test_unscaled"][1, protocol_6] == 1
    for key in ("X_train_scaled", "X_test_scaled", "X_train_unscaled", "X_test_unscaled"):
        assert not np.isnan(transformed[key]).any()
        assert not np.isinf(transformed[key]).any()


def _modeling_frame() -> pd.DataFrame:
    labels = (
        ["Benign"] * 20
        + ["DoS Hulk"] * 8
        + ["Infiltration"] * 6
        + ["Heartbleed"] * 6
    )
    categories = (
        ["BENIGN"] * 20
        + ["DoS"] * 8
        + ["Infiltration"] * 6
        + ["DoS"] * 6
    )
    source = (
        ["Benign-Monday-no-metadata.parquet"] * 24
        + ["DDoS-Friday-no-metadata.parquet"] * 16
    )
    rows = len(labels)
    duration = np.arange(rows, dtype=float)
    return pd.DataFrame(
        {
            "Flow Duration": duration,
            "Total Fwd Packets": duration,
            "Bwd PSH Flags": np.zeros(rows),
            "Protocol": np.where(np.arange(rows) % 2 == 0, 6, 17),
            "Label": labels,
            "Attack_Category": categories,
            "Is_Attack": np.array([0] * 20 + [1] * 20, dtype=np.int8),
            "Source_File": source,
        }
    )


def test_random_split_keeps_rare_labels_and_excludes_the_attack_flag() -> None:
    prepared = prepare_learning_frame(_modeling_frame())
    bundle = run_random_split(prepared, test_size=0.25, random_state=0)
    selected = bundle["summary"]["selected_features"]
    assert "Is_Attack" not in selected
    assert "Attack_Category" not in selected
    assert "Total Fwd Packets" in bundle["summary"]["redundant_features"]
    for row in bundle["summary"]["label_representation"]:
        assert row["in_both_partitions"]
    assert bundle["summary"]["nan_infinity_checks_passed"] is True
    assert bundle["summary"]["training_shape"][1] == bundle["summary"]["testing_shape"][1]


def test_day_split_holds_friday_out_of_training() -> None:
    frame = _modeling_frame()
    prepared = prepare_learning_frame(frame)
    bundle = run_day_split(prepared)
    assert bundle["summary"]["training_shape"][0] == 24
    assert bundle["summary"]["testing_shape"][0] == 16
    assert bundle["summary"]["fitted_on"] == "training_split_only"


def test_stage4_saved_baseline_contract() -> None:
    report_path = REPORTS_DIR / "module4_feature_report.json"
    x_train_path = PROCESSED_DATA_DIR / "X_train.npy"
    x_test_path = PROCESSED_DATA_DIR / "X_test.npy"
    y_train_path = PROCESSED_DATA_DIR / "y_train.npy"
    y_test_path = PROCESSED_DATA_DIR / "y_test.npy"
    y_train_multi_path = PROCESSED_DATA_DIR / "y_train_multiclass.npy"
    y_test_multi_path = PROCESSED_DATA_DIR / "y_test_multiclass.npy"
    for path in (
        report_path,
        x_train_path,
        x_test_path,
        y_train_path,
        y_test_path,
        y_train_multi_path,
        y_test_multi_path,
        MODELS_DIR / "imputer.pkl",
        MODELS_DIR / "variance_selector.pkl",
        MODELS_DIR / "scaler.pkl",
        MODELS_DIR / "selected_features.pkl",
        MODELS_DIR / "redundant_features.pkl",
        MODELS_DIR / "protocol_encoder.pkl",
        MODELS_DIR / "preprocessing_config.json",
    ):
        assert path.exists(), f"Missing Stage 4 artifact: {path}"

    x_train = np.load(x_train_path)
    x_test = np.load(x_test_path)
    y_train = np.load(y_train_path)
    y_test = np.load(y_test_path)
    y_train_multi = np.load(y_train_multi_path)
    y_test_multi = np.load(y_test_multi_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    answers = report["practical_assignment_answers"]

    assert x_train.shape == tuple(answers["training_shape"])
    assert x_test.shape == tuple(answers["testing_shape"])
    assert x_train.shape[1] == x_test.shape[1]
    assert x_train.shape[1] == answers["features_before_selection"] - answers[
        "correlated_features_removed"
    ]
    assert answers["constant_features_removed"] == 8
    assert answers["nan_infinity_checks_passed"] is True
    assert not np.isnan(x_train).any()
    assert not np.isinf(x_train).any()
    assert not np.isnan(x_test).any()
    assert not np.isinf(x_test).any()
    assert len(y_train) == len(x_train)
    assert len(y_test) == len(x_test)
    assert set(np.unique(y_train)).issubset({0, 1})
    assert len(y_train_multi) == len(y_train)
    assert len(y_test_multi) == len(y_test)
    assert "Infiltration" in set(y_train_multi.tolist())
    assert "Infiltration" in set(y_test_multi.tolist())
    assert abs(len(x_test) / (len(x_train) + len(x_test)) - 0.20) < 0.01
    for leaked in ("Label", "Attack_Category", "Is_Attack", "Source_File"):
        assert leaked not in report["random_split"]["selected_features"]
    for constant in report["policy"]["constant_features_removed"]:
        assert constant not in report["random_split"]["selected_features"]
