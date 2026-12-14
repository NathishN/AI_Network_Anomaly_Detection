"""Stage 6: Local Outlier Factor trained on a benign traffic sample.

LOF is fit with novelty=True on 50,000 BENIGN training flows drawn with a fixed
random seed. Attack labels are used only for evaluation. The Stage 4 matrices
are already RobustScaler outputs, so this script does not scale them again.

Run:
  .\\.venv\\Scripts\\python.exe -m src.lof_model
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
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler

from src.config import MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED, REPORTS_DIR, ensure_directories
from src.isolation_forest import load_stage4_split, to_binary_anomaly

PREDICTIONS_PATH: Path = REPORTS_DIR / "lof_predictions.csv"
METRICS_PATH: Path = REPORTS_DIR / "lof_metrics.json"
MODEL_PATH: Path = MODELS_DIR / "lof_model.pkl"
SAMPLE_SIZE: int = 50_000
N_NEIGHBORS: int = 35


def confirm_robust_scaling(X_train: np.ndarray) -> None:
    """Require the saved Stage 4 scaler and a training matrix centered by it."""
    scaler_path = MODELS_DIR / "scaler.pkl"
    if not scaler_path.exists():
        raise FileNotFoundError(
            f"No scaler found at {scaler_path}. LOF needs the Stage 4 RobustScaler matrices."
        )
    scaler = joblib.load(scaler_path)
    if not isinstance(scaler, RobustScaler):
        raise TypeError(f"Stage 4 scaler is {type(scaler).__name__}, not RobustScaler")
    if not np.isfinite(X_train).all():
        raise ValueError("X_train contains NaN or infinite values")
    max_abs_median = float(np.max(np.abs(np.median(X_train, axis=0))))
    if max_abs_median > 1e-6:
        raise ValueError(
            "X_train is not centered like a RobustScaler training matrix "
            f"(max absolute column median = {max_abs_median})"
        )
    print(f"Scaling check: {type(scaler).__name__} training medians are 0.")


def sample_benign_flows(
    X_train_normal: np.ndarray,
    sample_size: int = SAMPLE_SIZE,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """Draw a reproducible subset of benign training flows."""
    rng = np.random.default_rng(seed)
    size = min(sample_size, len(X_train_normal))
    indices = rng.choice(len(X_train_normal), size=size, replace=False)
    return X_train_normal[indices]


def train_lof(X_lof_train: np.ndarray) -> LocalOutlierFactor:
    """Fit a novelty LOF model on the benign sample."""
    model = LocalOutlierFactor(
        n_neighbors=N_NEIGHBORS,
        contamination="auto",
        novelty=True,
        n_jobs=-1,
    )
    model.fit(X_lof_train)
    return model


def evaluate_predictions(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    anomaly_scores: np.ndarray,
) -> dict[str, Any]:
    """Score LOF predictions against the binary attack labels."""
    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (
        int(value) for value in matrix.ravel()
    )
    report = classification_report(
        y_test,
        y_pred,
        target_names=["Normal", "Attack"],
        zero_division=0,
    )
    return {
        "confusion_matrix": matrix.tolist(),
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, anomaly_scores)),
        "pr_auc": float(average_precision_score(y_test, anomaly_scores)),
        "classification_report": report,
    }


def run_lof() -> dict[str, Any]:
    """Train LOF on 50,000 benign flows and evaluate it on the Stage 4 test split."""
    ensure_directories()
    X_train, X_test, y_train, y_test = load_stage4_split()
    confirm_robust_scaling(X_train)

    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    X_train_normal = X_train[y_train == 0]
    print("Benign training flows:", len(X_train_normal))
    X_lof_train = sample_benign_flows(X_train_normal)
    print("LOF training sample:", X_lof_train.shape)

    model = train_lof(X_lof_train)
    print("LOF training completed.")

    raw_predictions = model.predict(X_test)
    y_pred = to_binary_anomaly(raw_predictions)
    anomaly_scores = -model.score_samples(X_test)
    metrics = evaluate_predictions(y_test, y_pred, anomaly_scores)

    print("\nConfusion Matrix:")
    print(np.array(metrics["confusion_matrix"]))
    print("\nClassification Report:")
    print(metrics["classification_report"])
    print("\nLOF Evaluation Metrics")
    print("----------------------")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-score:  {metrics['f1']:.4f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"PR-AUC:    {metrics['pr_auc']:.4f}")

    joblib.dump(model, MODEL_PATH)
    np.savetxt(
        PREDICTIONS_PATH,
        np.column_stack((y_test, y_pred, anomaly_scores)),
        delimiter=",",
        header="actual_label,predicted_label,anomaly_score",
        comments="",
    )
    print("\nLOF model saved.")
    print("LOF predictions saved.")

    payload = {
        "training_shape": list(X_train.shape),
        "testing_shape": list(X_test.shape),
        "benign_training_flows": int(len(X_train_normal)),
        "lof_training_sample": list(X_lof_train.shape),
        "sample_seed": RANDOM_SEED,
        "n_neighbors": N_NEIGHBORS,
        "contamination": "auto",
        "novelty": True,
        "scaler": "RobustScaler",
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
    run_lof()
