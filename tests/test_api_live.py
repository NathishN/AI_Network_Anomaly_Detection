"""Stage 10 — Step 6: Live HTTP prediction tests for FastAPI backend.

Run against a running Uvicorn server on http://127.0.0.1:8001:
  .\\.venv\\Scripts\\python.exe tests\\test_api_live.py
"""

from __future__ import annotations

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


def load_test_data() -> tuple[np.ndarray, list[str]]:
    X_test = np.load(X_TEST_PATH)
    feature_names = [str(f) for f in joblib.load(FEATURE_PATH)]
    assert X_test.shape[1] == len(feature_names) == 45
    return X_test, feature_names


def create_payload(X: np.ndarray, feature_names: list[str]) -> dict:
    features = {name: float(value) for name, value in zip(feature_names, X)}
    return {
        "features": features,
        "telemetry": {
            "source_ip": "192.168.1.10",
            "destination_ip": "192.168.1.20",
            "source_port": 50000,
            "destination_port": 443,
            "protocol": "TCP",
        },
    }


@pytest.mark.skipif(
    not _server_is_reachable(),
    reason="Live Uvicorn server not running on http://127.0.0.1:8001",
)
def test_health() -> None:
    response = requests.get(f"{BASE_URL}/health", timeout=30)
    assert response.status_code == 200

    data = response.json()
    assert data["model_loaded"] is True
    assert data["feature_count"] == 45

    print("\nHEALTH TEST PASSED")
    print(data)


@pytest.mark.skipif(
    not _server_is_reachable(),
    reason="Live Uvicorn server not running on http://127.0.0.1:8001",
)
def test_single_prediction() -> None:
    X_test, feature_names = load_test_data()
    payload = create_payload(X_test[0], feature_names)

    response = requests.post(f"{BASE_URL}/predict", json=payload, timeout=60)
    assert response.status_code == 200, response.text

    result = response.json()
    required_fields = [
        "predicted_category",
        "anomaly_score",
        "anomaly_detected",
        "rf_confidence",
        "final_decision",
        "severity",
        "alert_generated",
    ]
    for field in required_fields:
        assert field in result

    print("\nSINGLE PREDICTION TEST PASSED")
    print(result)


@pytest.mark.skipif(
    not _server_is_reachable(),
    reason="Live Uvicorn server not running on http://127.0.0.1:8001",
)
def test_batch_prediction() -> None:
    X_test, feature_names = load_test_data()
    flows = [create_payload(X_test[i], feature_names) for i in range(5)]

    response = requests.post(
        f"{BASE_URL}/predict/batch",
        json={"flows": flows},
        timeout=120,
    )
    assert response.status_code == 200, response.text

    result = response.json()
    assert result["total_flows"] == 5
    assert len(result["predictions"]) == 5

    print("\nBATCH PREDICTION TEST PASSED")
    print("Total flows:", result["total_flows"])

    for index, prediction in enumerate(result["predictions"]):
        print(
            index + 1,
            prediction["predicted_category"],
            prediction["final_decision"],
            prediction["severity"],
        )


if __name__ == "__main__":
    test_health()
    test_single_prediction()
    test_batch_prediction()
    print("\nALL LIVE API TESTS PASSED")
