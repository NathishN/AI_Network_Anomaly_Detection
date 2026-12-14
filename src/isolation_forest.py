"""Stage 5: one-class Isolation Forest for network anomaly detection.

The forest is fit on BENIGN training flows only. Attack labels are used afterwards
to score the test split. Preprocessing is not fit again; this script reads the
Stage 4 matrices in ``data/processed``.

Run:
  .\\.venv\\Scripts\\python.exe -m src.isolation_forest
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
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED, REPORTS_DIR, ensure_directories

PREDICTIONS_PATH: Path = REPORTS_DIR / "isolation_forest_predictions.csv"
METRICS_PATH: Path = REPORTS_DIR / "isolation_forest_metrics.json"
MODEL_PATH: Path = MODELS_DIR / "isolation_forest.pkl"


def to_binary_anomaly(raw_predictions: np.ndarray) -> np.ndarray:
    """Map Isolation Forest output to 0 = normal, 1 = anomaly.

    scikit-learn uses 1 for inliers and -1 for outliers.
    """
    return np.where(raw_predictions == -1, 1, 0).astype(np.int8)


def anomaly_scores_from_decision(decision_scores: np.ndarray) -> np.ndarray:
    """Invert decision_function so larger scores mean more anomalous."""
    return -np.asarray(decision_scores, dtype=np.float64)


def load_stage4_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load the Stage 4 baseline matrices. Does not refit imputation or scaling."""
    paths = {
        "X_train": PROCESSED_DATA_DIR / "X_train.npy",
        "X_test": PROCESSED_DATA_DIR / "X_test.npy",
        "y_train": PROCESSED_DATA_DIR / "y_train.npy",
        "y_test": PROCESSED_DATA_DIR / "y_test.npy",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Stage 4 matrices are missing. Run `python -m src.feature_pipeline` first.\n"
            + "\n".join(missing)
        )
    X_train = np.load(paths["X_train"])
    X_test = np.load(paths["X_test"])
    y_train = np.load(paths["y_train"]).astype(np.int8)
    y_test = np.load(paths["y_test"]).astype(np.int8)
    if X_train.shape[0] != y_train.shape[0] or X_test.shape[0] != y_test.shape[0]:
        raise ValueError("Feature rows and label rows do not match")
    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError("Train and test feature counts differ")
    return X_train, X_test, y_train, y_test


def train_isolation_forest(X_train_normal: np.ndarray) -> IsolationForest:
    """Fit Isolation Forest on normal traffic only."""
    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        max_samples="auto",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X_train_normal)
    return model


def evaluate_predictions(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    anomaly_scores: np.ndarray,
) -> dict[str, Any]:
    """Score anomaly predictions against the binary attack labels."""
    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, anomaly_scores))
    pr_auc = float(average_precision_score(y_test, anomaly_scores))
    report = classification_report(
        y_test,
        y_pred,
        target_names=["Normal", "Attack"],
        zero_division=0,
    )
    true_negative, false_positive, false_negative, true_positive = (
        int(value) for value in matrix.ravel()
    )
    return {
        "confusion_matrix": matrix.tolist(),
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "classification_report": report,
    }


def save_predictions(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    anomaly_scores: np.ndarray,
    path: Path = PREDICTIONS_PATH,
) -> None:
    results = np.column_stack((y_test, y_pred, anomaly_scores))
    np.savetxt(
        path,
        results,
        delimiter=",",
        header="actual_label,predicted_label,anomaly_score",
        comments="",
    )


def run_isolation_forest() -> dict[str, Any]:
    """Train, evaluate, and save the Stage 5 Isolation Forest baseline."""
    ensure_directories()
    X_train, X_test, y_train, y_test = load_stage4_split()
    normal_count = int(np.sum(y_train == 0))
    attack_count = int(np.sum(y_train == 1))

    print("Training data:", X_train.shape)
    print("Testing data:", X_test.shape)
    print("\nTraining label distribution:")
    print("Normal:", normal_count)
    print("Attack:", attack_count)

    X_train_normal = X_train[y_train == 0]
    if len(X_train_normal) == 0:
        raise ValueError("No BENIGN training rows are available")
    if len(X_train_normal) != normal_count:
        raise ValueError("Benign training filter did not match the normal-label count")

    model = train_isolation_forest(X_train_normal)
    print("\nIsolation Forest training completed.")
    print(f"Trees fit on BENIGN rows only: {len(X_train_normal):,}")

    raw_predictions = model.predict(X_test)
    y_pred = to_binary_anomaly(raw_predictions)
    anomaly_scores = anomaly_scores_from_decision(model.decision_function(X_test))
    metrics = evaluate_predictions(y_test, y_pred, anomaly_scores)

    print("\nConfusion Matrix:")
    print(np.array(metrics["confusion_matrix"]))
    print("\nClassification Report:")
    print(metrics["classification_report"])
    print("\nEvaluation Metrics")
    print("------------------")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"PR-AUC:    {metrics['pr_auc']:.4f}")

    joblib.dump(model, MODEL_PATH)
    save_predictions(y_test, y_pred, anomaly_scores)
    print(f"\nModel saved: {MODEL_PATH}")
    print("Predictions saved successfully.")

    payload = {
        "training_shape": list(X_train.shape),
        "testing_shape": list(X_test.shape),
        "training_normal": normal_count,
        "training_attack_held_out_from_fit": attack_count,
        "benign_rows_used_for_fit": int(len(X_train_normal)),
        "contamination": "auto",
        "n_estimators": 200,
        "max_samples": "auto",
        "random_state": RANDOM_SEED,
        "score_direction": "higher anomaly_score means more anomalous",
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "roc_auc": metrics["roc_auc"],
        "pr_auc": metrics["pr_auc"],
        "confusion_matrix": metrics["confusion_matrix"],
        "true_negative": metrics["true_negative"],
        "false_positive": metrics["false_positive"],
        "false_negative": metrics["false_negative"],
        "true_positive": metrics["true_positive"],
        "model_path": str(MODEL_PATH),
        "predictions_path": str(PREDICTIONS_PATH),
    }
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Metrics saved: {METRICS_PATH}")
    return payload


if __name__ == "__main__":
    run_isolation_forest()
