"""Stage 7: shared-sample training and validation-only threshold selection.

Both models fit the same 50,000 BENIGN flows. F1-maximizing thresholds are
chosen on a validation split taken from the Stage 4 training matrix. The
Stage 4 test matrix is scored only after those thresholds are frozen.

Run:
  .\\.venv\\Scripts\\python.exe -m src.threshold_optimization
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor

from src.config import MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED, REPORTS_DIR, ensure_directories
from src.isolation_forest import load_stage4_split

COMPARISON_PATH: Path = REPORTS_DIR / "threshold_comparison.csv"
SAMPLE_SIZE: int = 50_000


def find_best_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, float, float, float]:
    """Return the validation threshold with the highest F1 score.

    ``precision_recall_curve`` appends a final precision/recall pair that has
    no threshold, so that pair is excluded from the search.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        raise ValueError("Precision-recall curve produced no thresholds")
    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )
    best_index = int(np.argmax(f1_values))
    return (
        float(thresholds[best_index]),
        float(precision[best_index]),
        float(recall[best_index]),
        float(f1_values[best_index]),
    )


def anomaly_scores(model: Any, features: np.ndarray, score_type: str) -> np.ndarray:
    """Return scores where a larger value means a more anomalous flow."""
    if score_type == "isolation_forest":
        return -model.decision_function(features)
    if score_type == "lof":
        return -model.score_samples(features)
    raise ValueError(f"Unknown score type: {score_type}")


def evaluate_model(
    name: str,
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    threshold: float,
    score_type: str,
) -> dict[str, Any]:
    """Score a frozen model and threshold on the untouched test split."""
    scores = anomaly_scores(model, X_test, score_type)
    predictions = (scores >= threshold).astype(int)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (
        int(value) for value in matrix.ravel()
    )
    precision = float(precision_score(y_test, predictions, zero_division=0))
    recall = float(recall_score(y_test, predictions, zero_division=0))
    f1 = float(f1_score(y_test, predictions, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, scores))
    pr_auc = float(average_precision_score(y_test, scores))

    print(f"\n{name}")
    print("-----------------------------")
    print("Confusion Matrix:")
    print(matrix)
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")

    return {
        "Model": name,
        "Threshold": threshold,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "TN": true_negative,
        "FP": false_positive,
        "FN": false_negative,
        "TP": true_positive,
    }


def run_threshold_optimization() -> pd.DataFrame:
    """Train both models on one benign sample and calibrate thresholds on validation data."""
    ensure_directories()
    X_train, X_test, y_train, y_test = load_stage4_split()

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=y_train,
    )
    X_benign = X_fit[y_fit == 0]
    sample_size = min(SAMPLE_SIZE, len(X_benign))
    indices = np.random.default_rng(RANDOM_SEED).choice(
        len(X_benign),
        size=sample_size,
        replace=False,
    )
    X_model_train = X_benign[indices]

    print("Common training sample:", X_model_train.shape)
    print("Validation shape:", X_val.shape)
    print("Test shape:", X_test.shape)

    if_model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        max_samples="auto",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    if_model.fit(X_model_train)

    lof_model = LocalOutlierFactor(
        n_neighbors=35,
        contamination="auto",
        novelty=True,
        n_jobs=-1,
    )
    lof_model.fit(X_model_train)

    if_threshold, if_val_precision, if_val_recall, if_val_f1 = find_best_threshold(
        y_val,
        anomaly_scores(if_model, X_val, "isolation_forest"),
    )
    lof_threshold, lof_val_precision, lof_val_recall, lof_val_f1 = find_best_threshold(
        y_val,
        anomaly_scores(lof_model, X_val, "lof"),
    )

    print("\nValidation Thresholds")
    print(
        "Isolation Forest:",
        (if_threshold, if_val_precision, if_val_recall, if_val_f1),
    )
    print(
        "LOF:",
        (lof_threshold, lof_val_precision, lof_val_recall, lof_val_f1),
    )

    if_results = evaluate_model(
        "Isolation Forest",
        if_model,
        X_test,
        y_test,
        if_threshold,
        "isolation_forest",
    )
    lof_results = evaluate_model(
        "LOF",
        lof_model,
        X_test,
        y_test,
        lof_threshold,
        "lof",
    )

    comparison = pd.DataFrame([if_results, lof_results])
    comparison.to_csv(COMPARISON_PATH, index=False)
    print("\nFinal comparison:")
    print(comparison.to_string(index=False))

    joblib.dump(
        {"model": if_model, "threshold": if_threshold},
        MODELS_DIR / "isolation_forest_calibrated.pkl",
    )
    joblib.dump(
        {"model": lof_model, "threshold": lof_threshold},
        MODELS_DIR / "lof_calibrated.pkl",
    )
    print("\nCalibrated models saved successfully.")
    print(f"Comparison saved: {COMPARISON_PATH}")
    return comparison


if __name__ == "__main__":
    run_threshold_optimization()
