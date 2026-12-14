"""Unit tests for Stage 11: Streamlit Security Monitoring Dashboard."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px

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
