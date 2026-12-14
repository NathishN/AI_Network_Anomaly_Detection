r"""Stage 9: Hybrid AI-Based Network Intrusion Detection Engine.

Combines:
  1. Calibrated Isolation Forest (primary unsupervised anomaly detector; optional LOF)
  2. 8-Class Random Forest (supervised attack category classifier)
  3. Non-overriding Hybrid Decision & Severity Engine + Structured Alert Generator

Run either way:
  .\.venv\Scripts\python.exe src\hybrid_nids.py
  .\.venv\Scripts\python.exe -m src.hybrid_nids
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd

from src.alert_engine import generate_alerts_from_dataframe
from src.config import MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR, ensure_directories

ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROCESSED_DATA_DIR
MODEL_DIR: Path = MODELS_DIR
REPORT_DIR: Path = REPORTS_DIR

RESULTS_CSV_PATH: Path = REPORT_DIR / "hybrid_nids_results.csv"
SUMMARY_JSON_PATH: Path = REPORT_DIR / "hybrid_nids_summary.json"
SAMPLE_ALERTS_JSON_PATH: Path = REPORT_DIR / "hybrid_nids_sample_alerts.json"

EXPECTED_CATEGORIES: set[str] = {
    "BENIGN",
    "Bot",
    "Brute Force",
    "DDoS",
    "DoS",
    "Infiltration",
    "PortScan",
    "Web Attack",
}


def make_decision(anomaly: int, predicted_class: str) -> str:
    """Combine unsupervised anomaly flag (0/1) with supervised 8-class prediction.

    Rule: A normal anomaly score NEVER overrides a known attack prediction from
    Random Forest, while an anomalous BENIGN prediction surfaces as SUSPICIOUS_UNKNOWN.
    """
    if predicted_class != "BENIGN":
        if int(anomaly) == 1:
            return "KNOWN_ATTACK_WITH_ANOMALY"
        return "KNOWN_ATTACK"

    if int(anomaly) == 1:
        return "SUSPICIOUS_UNKNOWN"

    return "BENIGN"


def calculate_severity(decision: str) -> str:
    """Assign operational SOC alert severity to a hybrid decision."""
    if decision == "KNOWN_ATTACK_WITH_ANOMALY":
        return "CRITICAL"
    if decision == "KNOWN_ATTACK":
        return "HIGH"
    if decision == "SUSPICIOUS_UNKNOWN":
        return "MEDIUM"
    return "LOW"


class HybridNIDSEngine:
    """Reusable Hybrid NIDS inference engine for CLI evaluation, FastAPI, and Streamlit."""

    def __init__(
        self,
        model_dir: Path = MODEL_DIR,
        anomaly_detector: str = "isolation_forest",
    ) -> None:
        self.model_dir = model_dir
        self.anomaly_detector = anomaly_detector

        self.feature_names: list[str] = [
            str(f) for f in joblib.load(model_dir / "selected_features.pkl")
        ]
        if len(self.feature_names) != 45:
            raise ValueError(
                f"Expected exactly 45 selected features, got {len(self.feature_names)}"
            )

        if anomaly_detector == "isolation_forest":
            artifact = joblib.load(model_dir / "isolation_forest_calibrated.pkl")
        elif anomaly_detector == "lof":
            artifact = joblib.load(model_dir / "lof_calibrated.pkl")
        else:
            raise ValueError(f"Unsupported anomaly_detector: {anomaly_detector!r}")

        self.anomaly_model = artifact["model"]
        self.anomaly_threshold: float = float(artifact["threshold"])
        self.rf_model = joblib.load(model_dir / "random_forest.pkl")
        self.classes: list[str] = [str(c) for c in self.rf_model.classes_]

        if set(self.classes) != EXPECTED_CATEGORIES:
            raise ValueError(
                f"Random Forest classes {set(self.classes)} do not match expected 8 categories"
            )

    def compute_anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """Compute continuous anomaly scores where larger values indicate more unusual traffic."""
        if self.anomaly_detector == "isolation_forest":
            return -np.asarray(self.anomaly_model.decision_function(X), dtype=np.float64)
        return -np.asarray(self.anomaly_model.score_samples(X), dtype=np.float64)

    def predict_dataframe(
        self,
        X: np.ndarray,
        y_actual: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Run hybrid anomaly + 8-class inference on a 45-feature matrix ``X``."""
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Expected 2D feature array with {len(self.feature_names)} columns, got {X_arr.shape}"
            )
        if not np.isfinite(X_arr).all():
            raise ValueError("Input feature matrix contains NaN or infinite values")

        anomaly_scores = self.compute_anomaly_scores(X_arr)
        anomaly_flags = (anomaly_scores >= self.anomaly_threshold).astype(int)

        rf_predictions = self.rf_model.predict(X_arr).astype(str)
        rf_probabilities = self.rf_model.predict_proba(X_arr)
        rf_confidence = np.max(rf_probabilities, axis=1)

        final_decisions = [
            make_decision(anom, pred_cls)
            for anom, pred_cls in zip(anomaly_flags, rf_predictions)
        ]
        severities = [calculate_severity(dec) for dec in final_decisions]

        data: dict[str, Any] = {}
        if y_actual is not None:
            data["Actual_Category"] = np.asarray(y_actual, dtype=str)
        data["Predicted_Category"] = rf_predictions
        data["Anomaly_Score"] = anomaly_scores
        data["Anomaly_Detected"] = anomaly_flags
        data["RF_Confidence"] = rf_confidence
        data["Final_Decision"] = final_decisions
        data["Severity"] = severities
        return pd.DataFrame(data)


def run_stage9() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute Stage 9 Hybrid NIDS evaluation on the held-out test set and save reports."""
    ensure_directories()

    print("Loading models...")
    engine = HybridNIDSEngine(model_dir=MODEL_DIR, anomaly_detector="isolation_forest")
    print(
        f"Isolation Forest loaded (calibrated threshold = {engine.anomaly_threshold:.6f})."
    )
    print("Random Forest loaded (8 traffic categories).")

    X_test = np.load(DATA_DIR / "X_test.npy")
    y_test = np.load(DATA_DIR / "y_test_multiclass.npy").astype(str)

    assert X_test.shape[1] == len(engine.feature_names) == 45
    assert len(X_test) == len(y_test)
    assert set(np.unique(y_test)).issubset(set(engine.classes)), (
        "Mismatch between y_test_multiclass categories and Random Forest classes"
    )

    print("Test data:", X_test.shape)

    results = engine.predict_dataframe(X_test, y_actual=y_test)

    decision_counts = {
        str(k): int(v) for k, v in results["Final_Decision"].value_counts().items()
    }
    severity_counts = {
        str(k): int(v) for k, v in results["Severity"].value_counts().items()
    }
    predicted_counts = {
        str(k): int(v) for k, v in results["Predicted_Category"].value_counts().items()
    }

    benign_flows = decision_counts.get("BENIGN", 0)
    suspicious_unknown_flows = decision_counts.get("SUSPICIOUS_UNKNOWN", 0)
    known_attack_only = decision_counts.get("KNOWN_ATTACK", 0)
    known_attack_with_anomaly = decision_counts.get("KNOWN_ATTACK_WITH_ANOMALY", 0)
    total_known_attacks = known_attack_only + known_attack_with_anomaly

    # Diagnostic: inspect ground-truth makeup of SUSPICIOUS_UNKNOWN flows
    suspicious_df = results[results["Final_Decision"] == "SUSPICIOUS_UNKNOWN"]
    suspicious_actual_breakdown = {
        str(k): int(v)
        for k, v in suspicious_df["Actual_Category"].value_counts().items()
    }
    attacks_rescued_by_if = int(
        (suspicious_df["Actual_Category"] != "BENIGN").sum()
    )

    # Diagnostic: combined binary detection rate (any non-BENIGN hybrid decision vs actual attack)
    actual_is_attack = results["Actual_Category"] != "BENIGN"
    hybrid_flagged = results["Final_Decision"] != "BENIGN"
    hybrid_tp = int((actual_is_attack & hybrid_flagged).sum())
    hybrid_fn = int((actual_is_attack & ~hybrid_flagged).sum())
    hybrid_fp = int((~actual_is_attack & hybrid_flagged).sum())
    hybrid_tn = int((~actual_is_attack & ~hybrid_flagged).sum())

    print("\nHYBRID NIDS SUMMARY")
    print("============================")

    print("\nFinal decision distribution:")
    print(results["Final_Decision"].value_counts().to_string())

    print("\nSeverity distribution:")
    print(results["Severity"].value_counts().to_string())

    print("\nPredicted attack distribution:")
    print(results["Predicted_Category"].value_counts().to_string())

    print("\nKey Counts:")
    print(f"  - Benign flows (LOW)                        : {benign_flows:,}")
    print(f"  - Suspicious / Unknown flows (MEDIUM)       : {suspicious_unknown_flows:,}")
    print(f"  - Known attacks (HIGH + CRITICAL combined)  : {total_known_attacks:,}")
    print(f"      * KNOWN_ATTACK (HIGH)                   : {known_attack_only:,}")
    print(f"      * KNOWN_ATTACK_WITH_ANOMALY (CRITICAL)  : {known_attack_with_anomaly:,}")
    print(
        f"  - True attacks rescued by Isolation Forest  : {attacks_rescued_by_if:,} "
        "(missed by RF as BENIGN, caught as SUSPICIOUS_UNKNOWN)"
    )

    results.to_csv(RESULTS_CSV_PATH, index=False)
    print("\nHybrid NIDS results saved:")
    print(RESULTS_CSV_PATH)

    sample_alerts = generate_alerts_from_dataframe(results, limit=100)
    SAMPLE_ALERTS_JSON_PATH.write_text(
        json.dumps(sample_alerts, indent=2), encoding="utf-8"
    )

    summary_payload: dict[str, Any] = {
        "test_rows": int(len(results)),
        "num_features": len(engine.feature_names),
        "anomaly_detector": engine.anomaly_detector,
        "anomaly_threshold": engine.anomaly_threshold,
        "final_decision_distribution": decision_counts,
        "severity_distribution": severity_counts,
        "predicted_category_distribution": predicted_counts,
        "assignment_metrics": {
            "benign_flows": benign_flows,
            "suspicious_unknown_flows": suspicious_unknown_flows,
            "known_attack_only": known_attack_only,
            "known_attack_with_anomaly": known_attack_with_anomaly,
            "total_known_attacks": total_known_attacks,
            "total_alerts_generated": int(hybrid_flagged.sum()),
        },
        "suspicious_unknown_actual_breakdown": suspicious_actual_breakdown,
        "true_attacks_rescued_by_anomaly_detector": attacks_rescued_by_if,
        "hybrid_binary_confusion": {
            "tn": hybrid_tn,
            "fp": hybrid_fp,
            "fn": hybrid_fn,
            "tp": hybrid_tp,
            "attack_detection_recall": round(
                hybrid_tp / max(hybrid_tp + hybrid_fn, 1), 6
            ),
        },
        "outputs": {
            "results_csv": str(RESULTS_CSV_PATH),
            "sample_alerts_json": str(SAMPLE_ALERTS_JSON_PATH),
        },
    }
    SUMMARY_JSON_PATH.write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    alerts_df = results[results["Final_Decision"] != "BENIGN"]
    print("\nRECENT SAMPLE ALERTS")
    print(alerts_df.head(15).to_string(index=False))

    if sample_alerts:
        print("\nSAMPLE STRUCTURED ALERT JSON (alert_engine.py):")
        print(json.dumps(sample_alerts[0], indent=2))

    print("\nHYBRID NIDS EXECUTION COMPLETED")
    return results, summary_payload


if __name__ == "__main__":
    run_stage9()
