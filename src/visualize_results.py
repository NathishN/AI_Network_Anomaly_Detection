"""Stage 5 charts for the Isolation Forest test-set predictions.

Run:
  .\\.venv\\Scripts\\python.exe -m src.visualize_results
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
)

from src.config import REPORTS_DIR
from src.isolation_forest import PREDICTIONS_PATH


def save_isolation_forest_charts(
    predictions_path: Path = PREDICTIONS_PATH,
    report_dir: Path = REPORTS_DIR,
) -> list[Path]:
    """Write the confusion matrix, ROC curve, and precision-recall curve."""
    if not predictions_path.exists():
        raise FileNotFoundError(
            f"Predictions not found at {predictions_path}. Run `python -m src.isolation_forest` first."
        )

    report_dir.mkdir(parents=True, exist_ok=True)
    results = np.genfromtxt(predictions_path, delimiter=",", names=True)
    y_true = results["actual_label"].astype(int)
    y_pred = results["predicted_label"].astype(int)
    scores = results["anomaly_score"]

    saved: list[Path] = []

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal", "Attack"]).plot()
    plt.title("Isolation Forest Confusion Matrix")
    plt.tight_layout()
    confusion_path = report_dir / "isolation_forest_confusion_matrix.png"
    plt.savefig(confusion_path, dpi=150)
    plt.close()
    saved.append(confusion_path)

    RocCurveDisplay.from_predictions(y_true, scores)
    plt.title("Isolation Forest ROC Curve")
    plt.tight_layout()
    roc_path = report_dir / "isolation_forest_roc_curve.png"
    plt.savefig(roc_path, dpi=150)
    plt.close()
    saved.append(roc_path)

    PrecisionRecallDisplay.from_predictions(y_true, scores)
    plt.title("Isolation Forest Precision-Recall Curve")
    plt.tight_layout()
    pr_path = report_dir / "isolation_forest_pr_curve.png"
    plt.savefig(pr_path, dpi=150)
    plt.close()
    saved.append(pr_path)

    print("All visualizations saved successfully.")
    for path in saved:
        print(path)
    return saved


if __name__ == "__main__":
    save_isolation_forest_charts()
