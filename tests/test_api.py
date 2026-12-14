"""Unit tests for Stage 10: FastAPI Backend startup, /health, and vectorized batching."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np

from api.dependencies import get_engine
from api.main import app, health_check, predict_batch, root
from api.schemas import BatchFlowRequest, FlowRequest

ROOT = Path(__file__).resolve().parent.parent


def test_root_and_health_endpoints() -> None:
    """Verify FastAPI app routes, root welcome response, and /health model initialization."""
    route_paths = {route.path for route in app.routes}
    assert {"/", "/health", "/predict", "/predict/batch", "/docs"}.issubset(route_paths)

    assert root() == {
        "message": "AI-Based Network Intrusion Detection API",
        "status": "running",
        "documentation": "/docs",
    }

    health = health_check()
    assert health.model_dump() == {
        "status": "healthy",
        "model_loaded": True,
        "feature_count": 45,
    }


def test_batch_uses_single_vectorized_engine_invocation() -> None:
    """Verify /predict/batch stacks flows into one (n, 45) matrix and calls predict_dataframe once."""
    X_test = np.load(ROOT / "data" / "processed" / "X_test.npy")
    feature_names = [str(f) for f in joblib.load(ROOT / "models" / "selected_features.pkl")]

    flows = [
        FlowRequest(features={name: float(val) for name, val in zip(feature_names, X_test[i])})
        for i in range(5)
    ]

    engine = get_engine()
    with patch.object(engine, "predict_dataframe", wraps=engine.predict_dataframe) as spy:
        resp = predict_batch(BatchFlowRequest(flows=flows))
        assert spy.call_count == 1
        assert spy.call_args.args[0].shape == (5, 45)

    assert resp.total_flows == 5
    assert len(resp.predictions) == 5
