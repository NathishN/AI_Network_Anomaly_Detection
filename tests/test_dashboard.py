"""Unit tests for Stage 11: Streamlit Security Monitoring Dashboard."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px

from dashboard.app import filter_results, format_readable_results

ROOT = Path(__file__).resolve().parent.parent


def test_dashboard_files_and_demo_data_contract() -> None:
    """Verify dashboard module, plotly, and 500-flow demo dataset schema."""
    app_path = ROOT / "dashboard" / "app.py"
    init_path = ROOT / "dashboard" / "__init__.py"
    assert init_path.exists()
    assert app_path.exists() and app_path.stat().st_size > 0

    feature_names = [
        str(name) for name in joblib.load(ROOT / "models" / "selected_features.pkl")
    ]
    assert len(feature_names) == 45

    X_test = np.load(ROOT / "data" / "processed" / "X_test.npy")
    demo_df = pd.DataFrame(X_test[:500], columns=feature_names)
    assert demo_df.shape == (500, 45)
    assert np.isfinite(demo_df.to_numpy(dtype=float)).all()
    assert px is not None


def test_format_readable_results_flattens_nested_alert_dicts() -> None:
    """Verify nested alert JSON dicts are flattened into readable scalar columns."""
    raw = pd.DataFrame(
        [
            {
                "predicted_category": "BENIGN",
                "final_decision": "BENIGN",
                "severity": "LOW",
                "anomaly_score": -0.14,
                "rf_confidence": 1.0,
                "alert_generated": False,
                "alert": None,
            },
            {
                "predicted_category": "DoS",
                "final_decision": "KNOWN_ATTACK_WITH_ANOMALY",
                "severity": "CRITICAL",
                "anomaly_score": 0.12,
                "rf_confidence": 0.99,
                "alert_generated": True,
                "alert": {
                    "alert_id": "abc-123",
                    "timestamp": "2026-12-14T06:00:00+00:00",
                    "source_ip": "192.168.1.10",
                    "destination_ip": "192.168.1.20",
                    "protocol": "TCP",
                },
            },
        ]
    )

    readable = format_readable_results(raw)
    assert "alert" not in readable.columns
    assert readable.loc[1, "alert_id"] == "abc-123"
    assert readable.loc[1, "source_ip"] == "192.168.1.10"
    assert pd.isna(readable.loc[0, "alert_id"])


def test_filter_results_by_category_and_severity() -> None:
    """Verify category and severity filters narrow prediction tables accurately."""
    df = pd.DataFrame(
        [
            {"predicted_category": "BENIGN", "severity": "LOW"},
            {"predicted_category": "DoS", "severity": "CRITICAL"},
            {"predicted_category": "DoS", "severity": "HIGH"},
            {"predicted_category": "DDoS", "severity": "CRITICAL"},
        ]
    )

    dos_critical = filter_results(df, categories=["DoS"], severities=["CRITICAL"])
    assert len(dos_critical) == 1
    assert dos_critical.iloc[0]["predicted_category"] == "DoS"
    assert dos_critical.iloc[0]["severity"] == "CRITICAL"
