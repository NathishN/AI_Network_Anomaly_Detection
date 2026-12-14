"""Stage 10 — Step 7: Live HTTP input validation tests for FastAPI backend.

Run against a running Uvicorn server on http://127.0.0.1:8001:
  .\\.venv\\Scripts\\python.exe tests\\test_api_validation.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pytest
import requests

BASE_URL = "http://127.0.0.1:8001"

ROOT = Path(__file__).resolve().parent.parent
X_TEST_PATH = ROOT / "data" / "processed" / "X_test.npy"
FEATURE_PATH = ROOT / "models" / "selected_features.pkl"


def _server_is_reachable() -> bool:
    try:
        resp = requests.get(f"{BASE_URL}/", timeout=1.5)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def load_sample() -> dict[str, float]:
    X = np.load(X_TEST_PATH)
    feature_names = [str(f) for f in joblib.load(FEATURE_PATH)]
    return {name: float(value) for name, value in zip(feature_names, X[0])}


def send_request(features: dict[str, float]) -> requests.Response:
    # Serialize with allow_nan=True so raw NaN/Infinity actually reaches the FastAPI server
    payload = json.dumps({"features": features}, allow_nan=True)
    return requests.post(
        f"{BASE_URL}/predict",
        data=payload,
        headers={"Content-Type": "application/json"},
        timeout=30,
    )


@pytest.mark.skipif(
    not _server_is_reachable(),
    reason="Live Uvicorn server not running on http://127.0.0.1:8001",
)
def test_missing_feature() -> None:
    features = load_sample()
    features.pop(next(iter(features)))
    response = send_request(features)
    assert response.status_code == 422


@pytest.mark.skipif(
    not _server_is_reachable(),
    reason="Live Uvicorn server not running on http://127.0.0.1:8001",
)
def test_extra_feature() -> None:
    features = load_sample()
    features["unexpected_feature"] = 10.0
    response = send_request(features)
    assert response.status_code == 422


@pytest.mark.skipif(
    not _server_is_reachable(),
    reason="Live Uvicorn server not running on http://127.0.0.1:8001",
)
def test_nan_feature() -> None:
    features = load_sample()
    features[next(iter(features))] = float("nan")
    response = send_request(features)
    assert response.status_code == 422


@pytest.mark.skipif(
    not _server_is_reachable(),
    reason="Live Uvicorn server not running on http://127.0.0.1:8001",
)
def test_infinite_feature() -> None:
    features = load_sample()
    features[next(iter(features))] = float("inf")
    response = send_request(features)
    assert response.status_code == 422


@pytest.mark.skipif(
    not _server_is_reachable(),
    reason="Live Uvicorn server not running on http://127.0.0.1:8001",
)
def test_invalid_port() -> None:
    features = load_sample()
    response = requests.post(
        f"{BASE_URL}/predict",
        json={
            "features": features,
            "telemetry": {"source_port": 70000},
        },
        timeout=30,
    )
    assert response.status_code == 422


@pytest.mark.skipif(
    not _server_is_reachable(),
    reason="Live Uvicorn server not running on http://127.0.0.1:8001",
)
def test_empty_batch() -> None:
    response = requests.post(
        f"{BASE_URL}/predict/batch",
        json={"flows": []},
        timeout=30,
    )
    assert response.status_code == 422


@pytest.mark.skipif(
    not _server_is_reachable(),
    reason="Live Uvicorn server not running on http://127.0.0.1:8001",
)
def test_batch_limit() -> None:
    features = load_sample()
    flows = [{"features": features} for _ in range(101)]
    response = requests.post(
        f"{BASE_URL}/predict/batch",
        json={"flows": flows},
        timeout=30,
    )
    assert response.status_code == 422


if __name__ == "__main__":
    tests = [
        test_missing_feature,
        test_extra_feature,
        test_nan_feature,
        test_infinite_feature,
        test_invalid_port,
        test_empty_batch,
        test_batch_limit,
    ]
    for test in tests:
        test()
        print(f"PASSED: {test.__name__}")

    print("\nAll API validation tests passed!")
