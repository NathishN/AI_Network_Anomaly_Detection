r"""Stage 3 (Module 3): Data Cleaning & Exploratory Data Analysis (EDA).

Implements Tasks 3.1 through 3.6:
  3.1 Load the CIC-IDS2017 stratified dataset (or a custom CSV/Parquet file)
  3.2 Inspect dataset structure, column types, summary stats, and target distribution
  3.3 Handle infinite values, missing values (median imputation), and data types
  3.4 Remove exact duplicate behavioral flows and physically invalid negative records
  3.5 Generate 5 cybersecurity EDA visualizations + variance & correlation analysis
  3.6 Save cleaned dataset (both Parquet and CSV) and JSON audit report

Run either way:
  .\.venv\Scripts\python.exe -m src.eda
  .\.venv\Scripts\python.exe src\eda.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Allow running directly via `python src/eda.py` as well as `python -m src.eda`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")  # Headless-safe rendering on Windows CLI & automated tests
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    ensure_directories,
    get_logger,
)
from src.data.loader import (
    SAMPLED_PARQUET_PATH,
    map_attack_category,
    normalize_raw_label,
)

logger = get_logger("src.eda")

CLEANED_PARQUET_PATH: Path = PROCESSED_DATA_DIR / "cic_ids2017_cleaned.parquet"
CLEANED_CSV_PATH: Path = PROCESSED_DATA_DIR / "cic_ids2017_cleaned.csv"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
EDA_REPORT_JSON_PATH: Path = REPORTS_DIR / "module3_eda_report.json"

METADATA_TARGET_COLS: set[str] = {
    "Label",
    "Attack_Category",
    "Is_Attack",
    "Source_File",
}

# Columns where negative values are physically impossible (CICFlowMeter clock-skew bugs).
# Note: `Init Fwd Win Bytes` and `Init Bwd Win Bytes` legitimately use -1 for UDP flows.
NON_NEGATIVE_FLOW_COLS: list[str] = [
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Fwd Header Length",
    "Bwd Header Length",
]


def load_raw_or_sampled_dataset(input_path: Path = SAMPLED_PARQUET_PATH) -> pd.DataFrame:
    """Task 3.1: Load network traffic dataset from Parquet or CSV and standardize headers."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input dataset not found at {input_path}. Run `python -m src.data.loader` first."
        )

    logger.info("Loading dataset from %s ...", input_path)
    if input_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(input_path)
    else:
        df = pd.read_csv(input_path, low_memory=False)

    # Standardize column names (strip leading/trailing spaces common in CIC-IDS2017 CSVs)
    df.columns = df.columns.str.strip()

    # Ensure normalized target columns exist even if user passed a raw CSV file
    if "Label" in df.columns:
        df["Label"] = df["Label"].astype(str).map(normalize_raw_label)
        if "Attack_Category" not in df.columns:
            df["Attack_Category"] = df["Label"].map(map_attack_category)
        if "Is_Attack" not in df.columns:
            df["Is_Attack"] = (df["Attack_Category"] != "BENIGN").astype(np.int8)

    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the 77 numeric network flow feature columns (excluding target/metadata cols)."""
    return [
        col
        for col in df.select_dtypes(include=np.number).columns
        if col not in METADATA_TARGET_COLS
    ]


def inspect_structure(df: pd.DataFrame, feature_cols: list[str]) -> dict[str, Any]:
    """Task 3.2: Summarize dataset dimensions, memory usage, key feature stats, and labels."""
    mem_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
    key_cols = [
        c
        for c in [
            "Flow Duration",
            "Total Fwd Packets",
            "Total Backward Packets",
            "Flow Bytes/s",
            "Flow Packets/s",
        ]
        if c in df.columns
    ]
    stats_df = df[key_cols].describe().T[["mean", "std", "min", "50%", "max"]]

    label_counts = {str(k): int(v) for k, v in df["Label"].value_counts().items()}
    category_counts = {
        str(k): int(v) for k, v in df["Attack_Category"].value_counts().items()
    }

    return {
        "initial_rows": int(len(df)),
        "initial_columns": int(df.shape[1]),
        "num_flow_features": len(feature_cols),
        "memory_usage_mb": round(float(mem_mb), 2),
        "key_feature_summary": stats_df.round(2).to_dict(orient="index"),
        "initial_label_counts": label_counts,
        "initial_category_counts": category_counts,
    }


def clean_network_dataset(
    df: pd.DataFrame, feature_cols: list[str]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Tasks 3.3 & 3.4: Audit and clean missing values, infinities, duplicates, and invalid records."""
    cleaned = df.copy()
    initial_rows = len(cleaned)

    # 1. Audit missing values BEFORE replacing infinities
    missing_before_series = cleaned[feature_cols].isnull().sum()
    missing_before_total = int(missing_before_series.sum())
    missing_cols_before = {
        str(col): int(cnt)
        for col, cnt in missing_before_series[missing_before_series > 0].items()
    }

    # 2. Audit infinite values (+Inf / -Inf from zero-duration flow rate division)
    inf_mask = np.isinf(cleaned[feature_cols])
    inf_before_series = inf_mask.sum()
    inf_before_total = int(inf_before_series.sum())
    inf_cols_before = {
        str(col): int(cnt)
        for col, cnt in inf_before_series[inf_before_series > 0].items()
    }

    # Replace +/-Inf with NaN, then impute numeric NaNs with column median
    if inf_before_total > 0:
        cleaned[feature_cols] = cleaned[feature_cols].replace([np.inf, -np.inf], np.nan)

    total_nans_to_impute = int(cleaned[feature_cols].isnull().sum().sum())
    imputed_medians: dict[str, float] = {}
    if total_nans_to_impute > 0:
        for col in feature_cols:
            if cleaned[col].isnull().any():
                med = float(cleaned[col].median())
                cleaned[col] = cleaned[col].fillna(med)
                imputed_medians[col] = med

    # 3. Remove physically impossible negative duration / rate / header length records
    present_non_neg = [c for c in NON_NEGATIVE_FLOW_COLS if c in cleaned.columns]
    invalid_neg_mask = (cleaned[present_non_neg] < 0).any(axis=1)
    invalid_negative_rows = int(invalid_neg_mask.sum())
    if invalid_negative_rows > 0:
        cleaned = cleaned.loc[~invalid_neg_mask].copy()

    # 4. Remove exact duplicate behavioral flow records (77 flow features + Label)
    # Deduplicating on feature vector + Label prevents identical cross-file flows
    # from leaking across Train and Test splits in Stage 4.
    dedup_subset = feature_cols + ["Label"]
    duplicate_rows = int(cleaned.duplicated(subset=dedup_subset).sum())
    if duplicate_rows > 0:
        cleaned = cleaned.drop_duplicates(subset=dedup_subset).copy()

    cleaned = cleaned.reset_index(drop=True)

    # Restore compact categorical dtypes
    for cat_col in ("Label", "Attack_Category", "Source_File"):
        if cat_col in cleaned.columns:
            cleaned[cat_col] = cleaned[cat_col].astype("category")

    remaining_missing = int(cleaned[feature_cols].isnull().sum().sum())
    remaining_inf = int(np.isinf(cleaned[feature_cols]).sum().sum())

    cleaning_summary = {
        "rows_before_cleaning": initial_rows,
        "missing_values_before": missing_before_total,
        "missing_columns_before": missing_cols_before,
        "infinite_values_before": inf_before_total,
        "infinite_columns_before": inf_cols_before,
        "total_imputed_cells": total_nans_to_impute,
        "imputed_medians": imputed_medians,
        "invalid_negative_rows_removed": invalid_negative_rows,
        "duplicate_rows_removed": duplicate_rows,
        "rows_after_cleaning": int(len(cleaned)),
        "remaining_missing_values": remaining_missing,
        "remaining_infinite_values": remaining_inf,
    }
    return cleaned, cleaning_summary


def analyze_variance_and_correlations(
    df: pd.DataFrame, feature_cols: list[str], corr_threshold: float = 0.95
) -> tuple[pd.Series, pd.DataFrame, dict[str, Any]]:
    """Task 3.5: Compute feature variances, zero-variance columns, and highly correlated pairs."""
    variances = df[feature_cols].var().sort_values(ascending=False)
    zero_var_cols = variances[variances == 0.0].index.tolist()
    active_cols = [c for c in feature_cols if c not in zero_var_cols]

    corr_matrix = df[active_cols].corr()

    # Find upper-triangle pairs with |r| >= corr_threshold for Stage 4 feature engineering
    high_corr_pairs: list[dict[str, Any]] = []
    cols = corr_matrix.columns.tolist()
    corr_vals = corr_matrix.to_numpy()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r_val = float(corr_vals[i, j])
            if abs(r_val) >= corr_threshold:
                high_corr_pairs.append(
                    {
                        "feature_a": cols[i],
                        "feature_b": cols[j],
                        "correlation": round(r_val, 4),
                    }
                )
    high_corr_pairs.sort(key=lambda item: abs(item["correlation"]), reverse=True)

    feature_analysis = {
        "top_15_variance_features": {
            str(k): float(v) for k, v in variances.head(15).items()
        },
        "top_5_variance_features": {
            str(k): float(v) for k, v in variances.head(5).items()
        },
        "zero_variance_columns": zero_var_cols,
        "active_non_constant_features": len(active_cols),
        "high_correlation_threshold": corr_threshold,
        "num_high_correlation_pairs": len(high_corr_pairs),
        "top_high_correlation_pairs": high_corr_pairs[:20],
    }
    return variances, corr_matrix, feature_analysis


def generate_eda_visualizations(
    df: pd.DataFrame,
    corr_matrix: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
    show_plots: bool = False,
) -> list[str]:
    """Task 3.4 / 3.5: Create and save all 5 EDA charts to `data/reports/figures/`."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved_files: list[str] = []

    # --- Analysis 1: Normal vs Attack Traffic Distribution (Linear + Log Scale) ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    cat_counts = df["Attack_Category"].astype(str).value_counts()
    palette = [
        "#2ecc71" if cat == "BENIGN" else "#e74c3c" for cat in cat_counts.index
    ]

    sns.barplot(
        x=cat_counts.index,
        y=cat_counts.values,
        hue=cat_counts.index,
        palette=palette,
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Network Traffic Distribution (Linear Scale)", fontweight="bold")
    axes[0].set_xlabel("Traffic Category")
    axes[0].set_ylabel("Number of Flows")
    axes[0].tick_params(axis="x", rotation=35)

    sns.barplot(
        x=cat_counts.index,
        y=cat_counts.values,
        hue=cat_counts.index,
        palette=palette,
        legend=False,
        ax=axes[1],
    )
    axes[1].set_yscale("log")
    axes[1].set_title(
        "Network Traffic Distribution (Log Scale — Rare Attacks Visible)",
        fontweight="bold",
    )
    axes[1].set_xlabel("Traffic Category")
    axes[1].set_ylabel("Number of Flows (Log10)")
    axes[1].tick_params(axis="x", rotation=35)
    for idx, val in enumerate(cat_counts.values):
        axes[1].text(idx, val * 1.15, f"{val:,}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    p1 = figures_dir / "01_traffic_distribution.png"
    fig.savefig(p1, dpi=150)
    if show_plots:
        plt.show()
    plt.close(fig)
    saved_files.append(str(p1))

    # --- Analysis 2: Flow Duration Distribution (Raw vs Log10 BENIGN vs Attack) ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    plot_sample = df.sample(min(50_000, len(df)), random_state=RANDOM_SEED).copy()
    plot_sample["Traffic_Type"] = np.where(
        plot_sample["Is_Attack"] == 1, "Attack", "BENIGN"
    )
    plot_sample["Log10_Flow_Duration"] = np.log10(plot_sample["Flow Duration"] + 1.0)

    sns.histplot(
        data=plot_sample,
        x="Flow Duration",
        hue="Traffic_Type",
        bins=50,
        palette={"BENIGN": "#2ecc71", "Attack": "#e74c3c"},
        ax=axes[0],
    )
    axes[0].set_title("Flow Duration Distribution (Microseconds)", fontweight="bold")
    axes[0].set_xlabel("Flow Duration (us)")
    axes[0].set_ylabel("Frequency")

    sns.histplot(
        data=plot_sample,
        x="Log10_Flow_Duration",
        hue="Traffic_Type",
        bins=50,
        kde=True,
        palette={"BENIGN": "#2ecc71", "Attack": "#e74c3c"},
        ax=axes[1],
    )
    axes[1].set_title("Log10(Flow Duration + 1) — BENIGN vs Attack", fontweight="bold")
    axes[1].set_xlabel("Log10(Flow Duration + 1)")
    axes[1].set_ylabel("Frequency")

    fig.tight_layout()
    p2 = figures_dir / "02_flow_duration_distribution.png"
    fig.savefig(p2, dpi=150)
    if show_plots:
        plt.show()
    plt.close(fig)
    saved_files.append(str(p2))

    # --- Analysis 3: Forward vs Backward Packet Distribution ---
    fig, ax = plt.subplots(figsize=(10, 6))
    scatter_sample = df.sample(min(8_000, len(df)), random_state=RANDOM_SEED).copy()
    scatter_sample["Attack_Category_Str"] = scatter_sample["Attack_Category"].astype(str)
    scatter_sample["Log10_Fwd_Packets"] = np.log10(
        scatter_sample["Total Fwd Packets"] + 1.0
    )
    scatter_sample["Log10_Bwd_Packets"] = np.log10(
        scatter_sample["Total Backward Packets"] + 1.0
    )

    sns.scatterplot(
        data=scatter_sample,
        x="Log10_Fwd_Packets",
        y="Log10_Bwd_Packets",
        hue="Attack_Category_Str",
        alpha=0.65,
        s=35,
        ax=ax,
    )
    ax.set_title(
        "Forward vs Backward Packet Count (Log10 Scale, n=8,000 Flows)",
        fontweight="bold",
    )
    ax.set_xlabel("Log10(Total Fwd Packets + 1)")
    ax.set_ylabel("Log10(Total Backward Packets + 1)")
    ax.legend(title="Attack Category", bbox_to_anchor=(1.02, 1), loc="upper left")

    fig.tight_layout()
    p3 = figures_dir / "03_fwd_vs_bwd_packets.png"
    fig.savefig(p3, dpi=150)
    if show_plots:
        plt.show()
    plt.close(fig)
    saved_files.append(str(p3))

    # --- Analysis 4: Network Traffic Volume (Flow Bytes/s) ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    plot_sample["Log10_Flow_Bytes_s"] = np.log10(plot_sample["Flow Bytes/s"] + 1.0)
    plot_sample["Attack_Category_Str"] = plot_sample["Attack_Category"].astype(str)

    sns.histplot(
        data=plot_sample,
        x="Log10_Flow_Bytes_s",
        hue="Traffic_Type",
        bins=50,
        kde=True,
        palette={"BENIGN": "#2ecc71", "Attack": "#e74c3c"},
        ax=axes[0],
    )
    axes[0].set_title("Network Flow Throughput: Log10(Flow Bytes/s + 1)", fontweight="bold")
    axes[0].set_xlabel("Log10(Flow Bytes/s + 1)")
    axes[0].set_ylabel("Frequency")

    sns.boxplot(
        data=plot_sample,
        x="Attack_Category_Str",
        y="Log10_Flow_Bytes_s",
        hue="Attack_Category_Str",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Flow Throughput by Category", fontweight="bold")
    axes[1].set_xlabel("Traffic Category")
    axes[1].set_ylabel("Log10(Flow Bytes/s + 1)")
    axes[1].tick_params(axis="x", rotation=35)

    fig.tight_layout()
    p4 = figures_dir / "04_flow_bytes_per_sec.png"
    fig.savefig(p4, dpi=150)
    if show_plots:
        plt.show()
    plt.close(fig)
    saved_files.append(str(p4))

    # --- Analysis 5: Feature Correlation Heatmap (69 Non-Constant Features) ---
    fig, ax = plt.subplots(figsize=(16, 13))
    sns.heatmap(
        corr_matrix,
        cmap="coolwarm",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        xticklabels=True,
        yticklabels=True,
        cbar_kws={"shrink": 0.75, "label": "Pearson Correlation (r)"},
        ax=ax,
    )
    ax.set_title(
        f"CIC-IDS2017 Network Feature Correlation Heatmap ({corr_matrix.shape[0]} Active Features)",
        fontweight="bold",
        fontsize=13,
    )
    ax.tick_params(axis="x", labelsize=6.5, rotation=90)
    ax.tick_params(axis="y", labelsize=6.5)

    fig.tight_layout()
    p5 = figures_dir / "05_feature_correlation_heatmap.png"
    fig.savefig(p5, dpi=150)
    if show_plots:
        plt.show()
    plt.close(fig)
    saved_files.append(str(p5))

    return saved_files


def run_stage3_eda(
    input_path: Path = SAMPLED_PARQUET_PATH,
    save_csv: bool = True,
    show_plots: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute the complete Stage 3 Data Cleaning & EDA pipeline."""
    ensure_directories()

    # Task 3.1: Load dataset
    raw_df = load_raw_or_sampled_dataset(input_path)
    feature_cols = get_feature_columns(raw_df)

    print("\n" + "=" * 78)
    print("  STAGE 3: DATA CLEANING & EXPLORATORY DATA ANALYSIS (CIC-IDS2017)")
    print("=" * 78)
    print(f"Loaded Input File       : {input_path}")
    print(f"Initial Dataset Shape   : {raw_df.shape} ({len(raw_df):,} flows x {raw_df.shape[1]} cols)")
    print("\n--- First 5 Network Flows (Selected Key Features) ---")
    preview_cols = [
        "Protocol",
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
        "Flow Bytes/s",
        "Label",
        "Attack_Category",
    ]
    print(raw_df[preview_cols].head(5).to_string())
    print("\n--- Last 5 Network Flows (Selected Key Features) ---")
    print(raw_df[preview_cols].tail(5).to_string())

    # Task 3.2: Structure & summary statistics
    structure_info = inspect_structure(raw_df, feature_cols)

    # Task 3.3 & 3.4: Clean dataset
    logger.info("Running data cleaning (NaN, Inf, invalid negatives, exact duplicates) ...")
    cleaned_df, cleaning_info = clean_network_dataset(raw_df, feature_cols)

    # Task 3.5: Variance & correlation analysis + 5 Visualizations
    logger.info("Computing feature variances and correlation matrix ...")
    variances, corr_matrix, feature_analysis = analyze_variance_and_correlations(
        cleaned_df, feature_cols
    )

    logger.info("Generating 5 EDA charts in %s ...", FIGURES_DIR)
    figure_paths = generate_eda_visualizations(
        cleaned_df, corr_matrix, figures_dir=FIGURES_DIR, show_plots=show_plots
    )

    # Task 3.6: Save cleaned dataset (Parquet + CSV)
    logger.info("Saving cleaned Parquet -> %s", CLEANED_PARQUET_PATH)
    cleaned_df.to_parquet(CLEANED_PARQUET_PATH, index=False)

    csv_saved_path: str | None = None
    if save_csv:
        logger.info("Saving cleaned CSV     -> %s", CLEANED_CSV_PATH)
        cleaned_df.to_csv(CLEANED_CSV_PATH, index=False)
        csv_saved_path = str(CLEANED_CSV_PATH)

    cleaned_cat_counts = {
        str(k): int(v) for k, v in cleaned_df["Attack_Category"].value_counts().items()
    }

    report: dict[str, Any] = {
        "structure_before_cleaning": structure_info,
        "cleaning_summary": cleaning_info,
        "cleaned_category_counts": cleaned_cat_counts,
        "feature_analysis": feature_analysis,
        "generated_figures": figure_paths,
        "outputs": {
            "cleaned_parquet": str(CLEANED_PARQUET_PATH),
            "cleaned_csv": csv_saved_path,
        },
        "practical_assignment_answers": {
            "exercise_1_total_flows_before": structure_info["initial_rows"],
            "exercise_1_total_flows_cleaned": cleaning_info["rows_after_cleaning"],
            "exercise_2_missing_values_before": cleaning_info["missing_values_before"],
            "exercise_2_infinite_values_before": cleaning_info["infinite_values_before"],
            "exercise_3_duplicate_records_removed": cleaning_info["duplicate_rows_removed"],
            "exercise_3_invalid_negative_records_removed": cleaning_info[
                "invalid_negative_rows_removed"
            ],
            "exercise_4_top_5_variance_features": feature_analysis[
                "top_5_variance_features"
            ],
            "exercise_5_traffic_distribution_graph": str(
                FIGURES_DIR / "01_traffic_distribution.png"
            ),
            "exercise_6_cleaned_csv_path": csv_saved_path,
        },
    }
    EDA_REPORT_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Console Summary & Practical Assignment Verification
    print("\n" + "-" * 78)
    print("  CLEANING & QUALITY AUDIT SUMMARY")
    print("-" * 78)
    print(f"Flows Before Cleaning          : {cleaning_info['rows_before_cleaning']:,}")
    print(f"Missing Values (NaN) Before    : {cleaning_info['missing_values_before']:,}")
    print(f"Infinite Values (+/-Inf) Before: {cleaning_info['infinite_values_before']:,}")
    print(f"Invalid Negative Flows Removed : {cleaning_info['invalid_negative_rows_removed']:,}")
    print(f"Exact Duplicate Flows Removed  : {cleaning_info['duplicate_rows_removed']:,}")
    print(f"Clean Flows Ready for Stage 4  : {cleaning_info['rows_after_cleaning']:,}")
    print(f"Remaining NaN / Inf After Clean: {cleaning_info['remaining_missing_values']} / {cleaning_info['remaining_infinite_values']}")

    print("\n" + "-" * 78)
    print("  TOP 5 HIGHEST-VARIANCE FEATURES (Exercise 4)")
    print("-" * 78)
    for rank, (feat, var_val) in enumerate(variances.head(5).items(), start=1):
        print(f"  {rank}. {feat:<26} : variance = {var_val:.4e}")

    print("\n" + "-" * 78)
    print(
        f"  ZERO-VARIANCE (CONSTANT) FEATURES DETECTED ({len(feature_analysis['zero_variance_columns'])} cols -> flag for Stage 4)"
    )
    print("-" * 78)
    print("  " + ", ".join(feature_analysis["zero_variance_columns"]))

    print("\n" + "-" * 78)
    print(
        f"  HIGHLY CORRELATED FEATURE PAIRS (|r| >= 0.95): {feature_analysis['num_high_correlation_pairs']} pairs found"
    )
    print("-" * 78)
    for pair in feature_analysis["top_high_correlation_pairs"][:8]:
        print(
            f"  - {pair['feature_a']:<26} <-> {pair['feature_b']:<26} (r = {pair['correlation']:+.4f})"
        )

    print("\n" + "-" * 78)
    print("  GENERATED EDA VISUALIZATIONS & ARTIFACTS")
    print("-" * 78)
    for fp in figure_paths:
        print(f"  [PNG]     {fp}")
    print(f"  [PARQUET] {CLEANED_PARQUET_PATH}")
    if csv_saved_path:
        print(f"  [CSV]     {csv_saved_path}")
    print(f"  [JSON]    {EDA_REPORT_JSON_PATH}")
    print("=" * 78)

    return cleaned_df, report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 3: CIC-IDS2017 Data Cleaning & Exploratory Data Analysis"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=SAMPLED_PARQUET_PATH,
        help="Path to input Parquet or CSV dataset",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Skip exporting the large CSV copy (Parquet is always saved)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open interactive Matplotlib windows in addition to saving PNGs",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_stage3_eda(
        input_path=args.input,
        save_csv=not args.no_csv,
        show_plots=args.show,
    )
