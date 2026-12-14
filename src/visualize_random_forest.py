r"""Stage 8 Visualizations: 8-Class Confusion Matrix & Top 15 Feature Importances.

Generates:
  - data/reports/random_forest_confusion_matrix.png
  - data/reports/random_forest_top_features.png

Run either way:
  .\.venv\Scripts\python.exe src\visualize_random_forest.py
  .\.venv\Scripts\python.exe -m src.visualize_random_forest
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from src.config import REPORTS_DIR

REPORT_DIR: Path = REPORTS_DIR
CM_PNG_PATH: Path = REPORT_DIR / "random_forest_confusion_matrix.png"
TOP_FEATURES_PNG_PATH: Path = REPORT_DIR / "random_forest_top_features.png"


def generate_random_forest_plots(report_dir: Path = REPORT_DIR) -> tuple[Path, Path]:
    """Render the 8-class confusion matrix and top-15 real-named feature importance bar chart."""
    predictions = pd.read_csv(report_dir / "random_forest_predictions.csv")
    y_true = predictions["Actual"].astype(str)
    y_pred = predictions["Predicted"].astype(str)

    # 1. 8-Class Confusion Matrix
    labels = sorted(y_true.unique())
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(11.5, 9))
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=35,
        values_format="d",
        colorbar=True,
    )
    ax.set_title(
        "Random Forest — 8-Class Network Traffic Confusion Matrix",
        fontweight="bold",
        fontsize=13,
        pad=12,
    )
    fig.tight_layout()
    cm_out = report_dir / "random_forest_confusion_matrix.png"
    fig.savefig(cm_out, dpi=300)
    plt.close(fig)

    # 2. Top 15 Feature Importances (with Stage 4 real feature names)
    importance = pd.read_csv(report_dir / "random_forest_feature_importance.csv")
    top_features = importance.head(15).sort_values("Importance", ascending=True)

    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    bars = ax.barh(
        top_features["Feature"],
        top_features["Importance"],
        color="#2c7bb6",
        edgecolor="#1b4f72",
    )
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.001,
            bar.get_y() + bar.get_height() / 2.0,
            f"{width:.4f}",
            va="center",
            ha="left",
            fontsize=8.5,
        )
    ax.set_xlim(0, float(top_features["Importance"].max()) * 1.14)
    ax.set_xlabel("Gini Feature Importance", fontweight="bold")
    ax.set_title(
        "Top 15 Random Forest Features (CIC-IDS2017 8-Class Attack Classifier)",
        fontweight="bold",
        fontsize=12.5,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    fig.tight_layout()
    feat_out = report_dir / "random_forest_top_features.png"
    fig.savefig(feat_out, dpi=300)
    plt.close(fig)

    print("Visualizations generated successfully:")
    print(f"  - {cm_out}")
    print(f"  - {feat_out}")
    return cm_out, feat_out


if __name__ == "__main__":
    generate_random_forest_plots()
