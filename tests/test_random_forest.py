"""Unit tests for Stage 8: Random Forest 8-Class Network Attack Classification."""

from __future__ import annotations

import json

import joblib
import pandas as pd

from src.random_forest import (
    CLASSIFICATION_REPORT_CSV,
    CONFUSION_MATRIX_CSV,
    FEATURE_IMPORTANCE_CSV,
    METRICS_JSON,
    MODEL_PATH,
    PREDICTIONS_CSV,
    SELECTED_FEATURES_PATH,
)
from src.visualize_random_forest import CM_PNG_PATH, TOP_FEATURES_PNG_PATH


def test_stage8_random_forest_artifacts_and_schema() -> None:
    """Verify trained Random Forest model, reports, real feature names, and visualizations."""
    for path in (
        MODEL_PATH,
        CLASSIFICATION_REPORT_CSV,
        CONFUSION_MATRIX_CSV,
        FEATURE_IMPORTANCE_CSV,
        PREDICTIONS_CSV,
        METRICS_JSON,
        CM_PNG_PATH,
        TOP_FEATURES_PNG_PATH,
    ):
        assert path.exists() and path.stat().st_size > 0, f"Missing artifact: {path}"

    rf_model = joblib.load(MODEL_PATH)
    assert set(rf_model.classes_) == {
        "BENIGN",
        "Bot",
        "Brute Force",
        "DDoS",
        "DoS",
        "Infiltration",
        "PortScan",
        "Web Attack",
    }
    assert rf_model.n_features_in_ == 45

    # Ensure real Stage 4 feature names were used (not generic Feature_0, Feature_1, ...)
    selected_features = joblib.load(SELECTED_FEATURES_PATH)
    imp_df = pd.read_csv(FEATURE_IMPORTANCE_CSV)
    assert len(imp_df) == 45
    assert set(imp_df["Feature"]) == set(selected_features)
    assert not imp_df["Feature"].str.startswith("Feature_").any()

    # Check high overall classification performance on held-out test split (80,705 rows)
    preds_df = pd.read_csv(PREDICTIONS_CSV)
    assert len(preds_df) == 80_705

    metrics = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    assert metrics["overall_metrics"]["accuracy"] > 0.98
    assert metrics["overall_metrics"]["weighted_f1"] > 0.98
