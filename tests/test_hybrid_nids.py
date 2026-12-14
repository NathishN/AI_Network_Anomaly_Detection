"""Unit and integration tests for Stage 9: Hybrid NIDS Decision & Alert Engine."""

from __future__ import annotations

import uuid
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import pytest

from src.alert_engine import generate_alert
from src.config import MODELS_DIR
from src.hybrid_nids import (
    EXPECTED_CATEGORIES,
    RESULTS_CSV_PATH,
    SAMPLE_ALERTS_JSON_PATH,
    SUMMARY_JSON_PATH,
    HybridNIDSEngine,
    calculate_severity,
    make_decision,
)


@pytest.mark.parametrize(
    ("predicted_class", "anomaly_flag", "expected_decision", "expected_severity"),
    [
        ("BENIGN", 0, "BENIGN", "LOW"),
        ("BENIGN", 1, "SUSPICIOUS_UNKNOWN", "MEDIUM"),
        ("DoS", 0, "KNOWN_ATTACK", "HIGH"),
        ("DoS", 1, "KNOWN_ATTACK_WITH_ANOMALY", "CRITICAL"),
        ("DDoS", 1, "KNOWN_ATTACK_WITH_ANOMALY", "CRITICAL"),
        ("Bot", 0, "KNOWN_ATTACK", "HIGH"),
    ],
)
def test_six_hybrid_decision_scenarios(
    predicted_class: str,
    anomaly_flag: int,
    expected_decision: str,
    expected_severity: str,
) -> None:
    """Verify all 6 required Stage 9 decision and severity rules."""
    decision = make_decision(anomaly_flag, predicted_class)
    severity = calculate_severity(decision)
    assert decision == expected_decision
    assert severity == expected_severity


def test_alert_engine_suppresses_benign_and_formats_alerts() -> None:
    """Verify generate_alert returns None for BENIGN and valid structured dict for alerts."""
    benign_row = {
        "Actual_Category": "BENIGN",
        "Predicted_Category": "BENIGN",
        "Anomaly_Score": -0.045,
        "RF_Confidence": 0.996,
        "Final_Decision": "BENIGN",
        "Severity": "LOW",
    }
    assert generate_alert(benign_row) is None

    attack_row = {
        "Actual_Category": "DoS",
        "Predicted_Category": "DoS",
        "Anomaly_Score": 0.142,
        "RF_Confidence": 0.985,
        "Final_Decision": "KNOWN_ATTACK_WITH_ANOMALY",
        "Severity": "CRITICAL",
    }
    alert = generate_alert(attack_row)
    assert alert is not None
    uuid.UUID(alert["alert_id"])
    datetime.fromisoformat(alert["timestamp"])
    assert alert["actual_category"] == "DoS"
    assert alert["predicted_category"] == "DoS"
    assert isinstance(alert["anomaly_score"], float)
    assert isinstance(alert["rf_confidence"], float)
    assert alert["decision"] == "KNOWN_ATTACK_WITH_ANOMALY"
    assert alert["severity"] == "CRITICAL"


def test_all_model_artifacts_load_and_support_45_features_and_8_categories() -> None:
    """Verify all Stage 5-8 model artifacts load cleanly and obey the 45-feature, 8-class schema."""
    required_artifacts = [
        "isolation_forest.pkl",
        "isolation_forest_calibrated.pkl",
        "lof_model.pkl",
        "lof_calibrated.pkl",
        "random_forest.pkl",
        "selected_features.pkl",
    ]
    for filename in required_artifacts:
        artifact_path = MODELS_DIR / filename
        assert artifact_path.exists(), f"Missing model artifact: {artifact_path}"
        loaded = joblib.load(artifact_path)
        assert loaded is not None

    engine = HybridNIDSEngine(model_dir=MODELS_DIR, anomaly_detector="isolation_forest")
    assert len(engine.feature_names) == 45
    assert set(engine.classes) == EXPECTED_CATEGORIES
    assert len(engine.classes) == 8


def test_hybrid_nids_results_integrity() -> None:
    """Verify saved hybrid NIDS predictions contain no missing values or NaN anomaly scores."""
    assert RESULTS_CSV_PATH.exists(), "Run `python src/hybrid_nids.py` first"
    assert SUMMARY_JSON_PATH.exists()
    assert SAMPLE_ALERTS_JSON_PATH.exists()

    results = pd.read_csv(RESULTS_CSV_PATH)
    assert len(results) == 80_705
    assert results["Predicted_Category"].isna().sum() == 0
    assert results["Final_Decision"].isna().sum() == 0
    assert results["Severity"].isna().sum() == 0
    assert results["Anomaly_Score"].isna().sum() == 0
    assert np.isfinite(results["Anomaly_Score"].to_numpy()).all()
    assert np.isfinite(results["RF_Confidence"].to_numpy()).all()
    assert set(results["Predicted_Category"].unique()).issubset(EXPECTED_CATEGORIES)
