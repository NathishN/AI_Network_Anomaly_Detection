r"""Stage 8: Supervised 8-Class Network Attack Classification with Random Forest.

Uses the Stage 4 preprocessed feature matrices (`X_train.npy`, `X_test.npy`),
the aligned 8-category targets (`y_train_multiclass.npy`, `y_test_multiclass.npy`),
and the exact 45 selected feature names (`models/selected_features.pkl`).

Run either way:
  .\.venv\Scripts\python.exe src\random_forest.py
  .\.venv\Scripts\python.exe -m src.random_forest
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    ensure_directories,
)

ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROCESSED_DATA_DIR
MODEL_DIR: Path = MODELS_DIR
REPORT_DIR: Path = REPORTS_DIR

MODEL_PATH: Path = MODEL_DIR / "random_forest.pkl"
SELECTED_FEATURES_PATH: Path = MODEL_DIR / "selected_features.pkl"
CLASSIFICATION_REPORT_CSV: Path = REPORT_DIR / "random_forest_classification_report.csv"
CONFUSION_MATRIX_CSV: Path = REPORT_DIR / "random_forest_confusion_matrix.csv"
FEATURE_IMPORTANCE_CSV: Path = REPORT_DIR / "random_forest_feature_importance.csv"
PREDICTIONS_CSV: Path = REPORT_DIR / "random_forest_predictions.csv"
METRICS_JSON: Path = REPORT_DIR / "random_forest_metrics.json"


def load_selected_feature_names(n_features: int, path: Path = SELECTED_FEATURES_PATH) -> list[str]:
    """Load the exact Stage 4 selected feature names (45 columns)."""
    if path.exists():
        names = [str(name) for name in joblib.load(path)]
        if len(names) != n_features:
            raise ValueError(
                f"Expected {n_features} feature names in {path}, found {len(names)}"
            )
        return names
    return [f"Feature_{i}" for i in range(n_features)]


def load_multiclass_split(
    data_dir: Path = DATA_DIR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and verify Stage 4 feature matrices and aligned 8-class target arrays."""
    X_train = np.load(data_dir / "X_train.npy")
    X_test = np.load(data_dir / "X_test.npy")
    y_train = np.load(data_dir / "y_train_multiclass.npy").astype(str)
    y_test = np.load(data_dir / "y_test_multiclass.npy").astype(str)

    assert X_train.shape[0] == len(y_train), "X_train and y_train row counts differ."
    assert X_test.shape[0] == len(y_test), "X_test and y_test row counts differ."
    assert X_train.shape[1] == X_test.shape[1], "X_train and X_test feature counts differ."
    assert np.isfinite(X_train).all(), "Non-finite values found in X_train."
    assert np.isfinite(X_test).all(), "Non-finite values found in X_test."

    train_classes = set(np.unique(y_train))
    test_classes = set(np.unique(y_test))
    assert train_classes == test_classes, (
        f"Training and test classes do not match: {train_classes ^ test_classes}"
    )
    return X_train, X_test, y_train, y_test


def build_random_forest(random_state: int = RANDOM_SEED) -> RandomForestClassifier:
    """Construct the class-weighted 300-tree Random Forest classifier."""
    return RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )


def run_stage8() -> dict[str, Any]:
    """Train, evaluate, and save the Stage 8 Random Forest 8-class classifier."""
    ensure_directories()
    started = time.perf_counter()

    # ==========================================
    # 1 & 2. LOAD DATA AND FEATURE NAMES
    # ==========================================
    X_train, X_test, y_train, y_test = load_multiclass_split(DATA_DIR)
    feature_names = load_selected_feature_names(X_train.shape[1], SELECTED_FEATURES_PATH)

    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)
    print("Training labels:", y_train.shape)
    print("Testing labels:", y_test.shape)
    print(f"Loaded feature names: {len(feature_names)} Stage 4 schema columns")

    # ==========================================
    # 3. CLASS DISTRIBUTION
    # ==========================================
    print("\nClass distribution (Training):")
    print(pd.Series(y_train).value_counts().to_string())

    # ==========================================
    # 4 & 5. INITIALIZE AND TRAIN RANDOM FOREST
    # ==========================================
    rf_model = build_random_forest(random_state=RANDOM_SEED)

    print("\nTraining Random Forest (300 trees, balanced_subsample)...")
    train_t0 = time.perf_counter()
    rf_model.fit(X_train, y_train)
    train_seconds = time.perf_counter() - train_t0
    print(f"Training completed successfully in {train_seconds:.2f}s.")

    # ==========================================
    # 6. GENERATE PREDICTIONS
    # ==========================================
    infer_t0 = time.perf_counter()
    y_pred = rf_model.predict(X_test)
    y_prob = rf_model.predict_proba(X_test)
    infer_seconds = time.perf_counter() - infer_t0

    # ==========================================
    # 7. OVERALL EVALUATION METRICS
    # ==========================================
    accuracy = float(accuracy_score(y_test, y_pred))
    balanced_acc = float(balanced_accuracy_score(y_test, y_pred))
    macro_precision = float(
        precision_score(y_test, y_pred, average="macro", zero_division=0)
    )
    macro_recall = float(
        recall_score(y_test, y_pred, average="macro", zero_division=0)
    )
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    print("\nOVERALL METRICS")
    print("========================")
    print(f"Accuracy:          {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Balanced Accuracy: {balanced_acc:.4f} ({balanced_acc * 100:.2f}%)")
    print(f"Macro Precision:   {macro_precision:.4f} ({macro_precision * 100:.2f}%)")
    print(f"Macro Recall:      {macro_recall:.4f} ({macro_recall * 100:.2f}%)")
    print(f"Macro F1:          {macro_f1:.4f} ({macro_f1 * 100:.2f}%)")
    print(f"Weighted F1:       {weighted_f1:.4f} ({weighted_f1 * 100:.2f}%)")

    # ==========================================
    # 8. PER-CLASS CLASSIFICATION REPORT
    # ==========================================
    class_labels = list(rf_model.classes_)
    report = classification_report(
        y_test,
        y_pred,
        labels=class_labels,
        zero_division=0,
        output_dict=True,
    )
    report_df = pd.DataFrame(report).transpose()

    print("\nPER-CLASS CLASSIFICATION REPORT")
    print(report_df.round(4).to_string())
    report_df.to_csv(CLASSIFICATION_REPORT_CSV)

    # ==========================================
    # 9. CONFUSION MATRIX
    # ==========================================
    cm = confusion_matrix(y_test, y_pred, labels=class_labels)
    cm_df = pd.DataFrame(cm, index=class_labels, columns=class_labels)

    print("\nCONFUSION MATRIX (Rows = Actual, Columns = Predicted)")
    print(cm_df.to_string())
    cm_df.to_csv(CONFUSION_MATRIX_CSV)

    # ==========================================
    # 10. MULTICLASS ROC-AUC (One-vs-Rest)
    # ==========================================
    macro_roc_auc: float | None = None
    weighted_roc_auc: float | None = None
    try:
        macro_roc_auc = float(
            roc_auc_score(
                y_test,
                y_prob,
                labels=class_labels,
                multi_class="ovr",
                average="macro",
            )
        )
        weighted_roc_auc = float(
            roc_auc_score(
                y_test,
                y_prob,
                labels=class_labels,
                multi_class="ovr",
                average="weighted",
            )
        )
        print("\nMULTICLASS ROC-AUC")
        print(f"Macro ROC-AUC:    {macro_roc_auc:.4f} ({macro_roc_auc * 100:.2f}%)")
        print(f"Weighted ROC-AUC: {weighted_roc_auc:.4f} ({weighted_roc_auc * 100:.2f}%)")
    except ValueError as error:
        print("\nROC-AUC could not be calculated:")
        print(error)

    # ==========================================
    # 11. FEATURE IMPORTANCE (REAL SCHEMA NAMES)
    # ==========================================
    feature_importance = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": rf_model.feature_importances_,
        }
    ).sort_values(by="Importance", ascending=False, ignore_index=True)

    print("\nTOP 20 IMPORTANT FEATURES")
    print(feature_importance.head(20).to_string(index=False))
    feature_importance.to_csv(FEATURE_IMPORTANCE_CSV, index=False)

    # ==========================================
    # 12. SAVE PREDICTIONS
    # ==========================================
    predictions_df = pd.DataFrame(
        {
            "Actual": y_test,
            "Predicted": y_pred,
            "Confidence": np.round(y_prob.max(axis=1), 6),
        }
    )
    predictions_df.to_csv(PREDICTIONS_CSV, index=False)

    # ==========================================
    # 13. SAVE MODEL & STRUCTURED METRICS JSON
    # ==========================================
    joblib.dump(rf_model, MODEL_PATH)
    print("\nModel saved:", MODEL_PATH)

    per_class_recall = {
        cls: float(report[cls]["recall"]) for cls in class_labels if cls in report
    }
    metrics_payload: dict[str, Any] = {
        "model": "RandomForestClassifier",
        "hyperparameters": {
            "n_estimators": 300,
            "max_features": "sqrt",
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "class_weight": "balanced_subsample",
            "random_state": RANDOM_SEED,
        },
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "num_features": int(X_train.shape[1]),
        "classes": class_labels,
        "train_seconds": round(train_seconds, 2),
        "inference_seconds": round(infer_seconds, 2),
        "overall_metrics": {
            "accuracy": accuracy,
            "balanced_accuracy": balanced_acc,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "macro_roc_auc": macro_roc_auc,
            "weighted_roc_auc": weighted_roc_auc,
        },
        "per_class_recall": per_class_recall,
        "per_class_report": {
            cls: {
                "precision": float(report[cls]["precision"]),
                "recall": float(report[cls]["recall"]),
                "f1_score": float(report[cls]["f1-score"]),
                "support": int(report[cls]["support"]),
            }
            for cls in class_labels
        },
        "confusion_matrix": {
            "labels": class_labels,
            "matrix": cm.tolist(),
        },
        "top_15_features": feature_importance.head(15).to_dict(orient="records"),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    METRICS_JSON.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # ==========================================
    # 14. FINAL SUMMARY
    # ==========================================
    print("\nSTAGE 8 COMPLETED")
    print("========================")
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Number of features:", X_train.shape[1])
    print("Number of classes:", len(rf_model.classes_))
    print("Model:", MODEL_PATH)
    print("Metrics JSON:", METRICS_JSON)
    print("Reports:", REPORT_DIR)

    return metrics_payload


if __name__ == "__main__":
    run_stage8()
