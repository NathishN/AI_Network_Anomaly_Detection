"""Stage 4, Tasks 4.7–4.8: leakage-safe feature pipeline.

Fits imputation, zero-variance filtering, correlation screening, protocol
one-hot encoding, and RobustScaler on the training split only. Saves the
stratified 80/20 baseline used by Stage 5, plus a Monday–Thursday / Friday
day split for the generalization check.

Run:
  .\\.venv\\Scripts\\python.exe -m src.feature_pipeline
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
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.config import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    ensure_directories,
    get_logger,
)
from src.feature_engineering import (
    CORRELATION_THRESHOLD,
    collection_day,
    correlation_screening,
    run_feature_inspection,
)

logger = get_logger("src.feature_pipeline")

REPORT_PATH: Path = REPORTS_DIR / "module4_feature_report.json"

RARE_LABELS: tuple[str, ...] = (
    "Infiltration",
    "Heartbleed",
    "Web Attack - SQL Injection",
)

MATRIX_KEYS: tuple[str, ...] = (
    "X_train_scaled",
    "X_test_scaled",
    "X_train_unscaled",
    "X_test_unscaled",
)


def _replace_non_finite(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace +/- infinity with NaN so the training-fitted median imputer can fill them."""
    cleaned = frame.copy()
    numeric_columns = cleaned.select_dtypes(include=np.number).columns
    cleaned[numeric_columns] = cleaned[numeric_columns].replace([np.inf, -np.inf], np.nan)
    return cleaned


def _category_value(value: Any) -> int | str:
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)) and float(value).is_integer():
        return int(value)
    return str(value)


def _finite_report(name: str, values: np.ndarray) -> dict[str, int]:
    nan_count = int(np.isnan(values).sum())
    inf_count = int(np.isinf(values).sum())
    if nan_count or inf_count:
        raise ValueError(f"{name} contains {nan_count} NaN and {inf_count} infinite values")
    return {"nan": nan_count, "inf": inf_count}


def fit_transform_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    threshold: float = CORRELATION_THRESHOLD,
) -> dict[str, Any]:
    """Fit preprocessing on ``X_train`` and apply it to both partitions.

    Protocol is one-hot encoded from categories observed in training. Those dummy
    columns stay together: they are one nominal variable, and Pearson correlation
    between mutually exclusive dummies would delete a protocol level. Correlation
    screening runs on the remaining numeric columns only.
    """
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Train and test feature columns differ before preprocessing")

    train = _replace_non_finite(X_train)
    test = _replace_non_finite(X_test)

    protocol_encoder: OneHotEncoder | None = None
    protocol_names: list[str] = []
    protocol_categories: list[int | str] = []
    unseen_test_protocols: list[int | str] = []
    train_protocol = None
    test_protocol = None

    if "Protocol" in train.columns:
        train_codes = {_category_value(value) for value in train["Protocol"].unique()}
        test_codes = {_category_value(value) for value in test["Protocol"].unique()}
        unseen_test_protocols = sorted(test_codes - train_codes, key=str)
        protocol_encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            dtype=np.int8,
        )
        train_protocol = protocol_encoder.fit_transform(train[["Protocol"]])
        test_protocol = protocol_encoder.transform(test[["Protocol"]])
        protocol_names = protocol_encoder.get_feature_names_out(["Protocol"]).tolist()
        protocol_categories = [
            _category_value(value) for value in protocol_encoder.categories_[0]
        ]
        train = train.drop(columns=["Protocol"])
        test = test.drop(columns=["Protocol"])

    numeric_columns = train.columns.tolist()
    non_numeric = train.select_dtypes(exclude=np.number).columns.tolist()
    if non_numeric:
        raise ValueError(f"Non-numeric columns remained after encoding: {non_numeric}")

    imputer = SimpleImputer(strategy="median")
    train_imputed = pd.DataFrame(imputer.fit_transform(train), columns=numeric_columns)
    test_imputed = pd.DataFrame(imputer.transform(test), columns=numeric_columns)

    variance_selector = VarianceThreshold(threshold=0.0)
    variance_selector.fit(train_imputed)
    kept_mask = variance_selector.get_support()
    kept_columns = [column for column, keep in zip(numeric_columns, kept_mask) if keep]
    zero_variance_removed = [
        column for column, keep in zip(numeric_columns, kept_mask) if not keep
    ]
    train_kept = train_imputed.loc[:, kept_columns]
    test_kept = test_imputed.loc[:, kept_columns]

    redundant_features, training_pairs = correlation_screening(train_kept, threshold=threshold)
    train_reduced = train_kept.drop(columns=redundant_features)
    test_reduced = test_kept.drop(columns=redundant_features)

    if train_protocol is not None:
        train_reduced = pd.concat(
            [train_reduced.reset_index(drop=True), pd.DataFrame(train_protocol, columns=protocol_names)],
            axis=1,
        )
        test_reduced = pd.concat(
            [test_reduced.reset_index(drop=True), pd.DataFrame(test_protocol, columns=protocol_names)],
            axis=1,
        )

    if list(train_reduced.columns) != list(test_reduced.columns):
        raise ValueError("Train and test columns diverged during feature selection")
    if train_reduced.shape[1] == 0:
        raise ValueError("Feature selection removed every column")

    scaler = RobustScaler()
    X_train_scaled = np.asarray(scaler.fit_transform(train_reduced), dtype=np.float64)
    X_test_scaled = np.asarray(scaler.transform(test_reduced), dtype=np.float64)
    X_train_unscaled = train_reduced.to_numpy(dtype=np.float64)
    X_test_unscaled = test_reduced.to_numpy(dtype=np.float64)

    finite_checks = {
        "X_train_scaled": _finite_report("X_train_scaled", X_train_scaled),
        "X_test_scaled": _finite_report("X_test_scaled", X_test_scaled),
        "X_train_unscaled": _finite_report("X_train_unscaled", X_train_unscaled),
        "X_test_unscaled": _finite_report("X_test_unscaled", X_test_unscaled),
    }

    return {
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "X_train_unscaled": X_train_unscaled,
        "X_test_unscaled": X_test_unscaled,
        "selected_features": train_reduced.columns.tolist(),
        "redundant_features": redundant_features,
        "training_correlation_pairs": [
            {"feature_a": feature_a, "feature_b": feature_b, "correlation": round(r_value, 6)}
            for feature_a, feature_b, r_value in training_pairs
        ],
        "features_before_selection": int(len(kept_columns) + len(protocol_names)),
        "zero_variance_removed": zero_variance_removed,
        "imputer": imputer,
        "variance_selector": variance_selector,
        "scaler": scaler,
        "protocol_encoder": protocol_encoder,
        "protocol_categories": protocol_categories,
        "protocol_feature_names": protocol_names,
        "protocol_values_in_test_not_in_train": unseen_test_protocols,
        "numeric_columns_imputed": numeric_columns,
        "columns_after_variance": kept_columns,
        "finite_checks": finite_checks,
        "columns_match": True,
        "fitted_on": "training_split_only",
    }


def _representation(y_train: pd.Series, y_test: pd.Series) -> list[dict[str, Any]]:
    train_counts = y_train.value_counts()
    test_counts = y_test.value_counts()
    labels = list(dict.fromkeys([*train_counts.index.tolist(), *test_counts.index.tolist()]))
    rows: list[dict[str, Any]] = []
    for label in labels:
        train_n = int(train_counts.get(label, 0))
        test_n = int(test_counts.get(label, 0))
        rows.append(
            {
                "label": str(label),
                "train": train_n,
                "test": test_n,
                "in_both_partitions": train_n > 0 and test_n > 0,
            }
        )
    return rows


def _split_summary(
    name: str,
    y_binary_train: pd.Series,
    y_binary_test: pd.Series,
    y_multi_train: pd.Series,
    y_multi_test: pd.Series,
    y_label_train: pd.Series,
    y_label_test: pd.Series,
    transformed: dict[str, Any],
) -> dict[str, Any]:
    label_rows = _representation(y_label_train, y_label_test)
    summary = {
        "name": name,
        "training_shape": [int(v) for v in transformed["X_train_scaled"].shape],
        "testing_shape": [int(v) for v in transformed["X_test_scaled"].shape],
        "features_before_selection": transformed["features_before_selection"],
        "correlated_features_removed": len(transformed["redundant_features"]),
        "redundant_features": list(transformed["redundant_features"]),
        "selected_features": list(transformed["selected_features"]),
        "zero_variance_removed_on_train": list(transformed["zero_variance_removed"]),
        "training_correlation_pair_count": len(transformed["training_correlation_pairs"]),
        "training_correlation_pairs": transformed["training_correlation_pairs"],
        "protocol_categories": transformed["protocol_categories"],
        "protocol_feature_names": transformed["protocol_feature_names"],
        "protocol_values_in_test_not_in_train": transformed[
            "protocol_values_in_test_not_in_train"
        ],
        "binary_train_counts": {
            str(key): int(value) for key, value in y_binary_train.value_counts().items()
        },
        "binary_test_counts": {
            str(key): int(value) for key, value in y_binary_test.value_counts().items()
        },
        "multiclass_representation": _representation(y_multi_train, y_multi_test),
        "label_representation": label_rows,
        "rare_label_checks": {
            label: next(row for row in label_rows if row["label"] == label)
            for label in RARE_LABELS
            if any(row["label"] == label for row in label_rows)
        },
        "finite_checks": transformed["finite_checks"],
        "columns_match": transformed["columns_match"],
        "fitted_on": transformed["fitted_on"],
        "numeric_columns_imputed": list(transformed["numeric_columns_imputed"]),
        "nan_infinity_checks_passed": True,
    }
    train_total = sum(summary["binary_train_counts"].values())
    test_total = sum(summary["binary_test_counts"].values())
    if train_total != summary["training_shape"][0] or test_total != summary["testing_shape"][0]:
        raise ValueError("Label rows do not match the feature matrices")
    return summary


def _dump_transformers(directory: Path, transformed: dict[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(transformed["imputer"], directory / "imputer.pkl")
    joblib.dump(transformed["variance_selector"], directory / "variance_selector.pkl")
    joblib.dump(transformed["scaler"], directory / "scaler.pkl")
    joblib.dump(transformed["selected_features"], directory / "selected_features.pkl")
    joblib.dump(transformed["redundant_features"], directory / "redundant_features.pkl")
    if transformed["protocol_encoder"] is not None:
        joblib.dump(transformed["protocol_encoder"], directory / "protocol_encoder.pkl")


def _save_targets(
    directory: Path,
    names: dict[str, str],
    y_binary_train: pd.Series,
    y_binary_test: pd.Series,
    y_multi_train: pd.Series,
    y_multi_test: pd.Series,
    y_label_train: pd.Series,
    y_label_test: pd.Series,
) -> None:
    np.save(directory / names["y_train"], y_binary_train.to_numpy(dtype=np.int8))
    np.save(directory / names["y_test"], y_binary_test.to_numpy(dtype=np.int8))
    np.save(directory / names["y_train_multiclass"], np.asarray(y_multi_train, dtype="U64"))
    np.save(directory / names["y_test_multiclass"], np.asarray(y_multi_test, dtype="U64"))
    np.save(directory / names["y_train_label"], np.asarray(y_label_train, dtype="U64"))
    np.save(directory / names["y_test_label"], np.asarray(y_label_test, dtype="U64"))


def _save_matrices(directory: Path, names: dict[str, str], transformed: dict[str, Any]) -> None:
    for key, filename in names.items():
        if key in MATRIX_KEYS:
            np.save(directory / filename, transformed[key])


def _release_matrices(transformed: dict[str, Any]) -> None:
    for key in MATRIX_KEYS:
        transformed.pop(key, None)


def run_random_split(
    prepared: dict[str, Any],
    test_size: float = 0.20,
    random_state: int = RANDOM_SEED,
    threshold: float = CORRELATION_THRESHOLD,
) -> dict[str, Any]:
    """Stratified 80/20 split. Stratify on the granular label so rare subtypes remain in both sides."""
    label_counts = prepared["y_label"].value_counts()
    too_rare = label_counts[label_counts < 2]
    if not too_rare.empty:
        raise ValueError(
            "Stratified split needs at least two rows of every granular label. "
            f"Found: {too_rare.to_dict()}"
        )

    (
        X_train,
        X_test,
        y_binary_train,
        y_binary_test,
        y_multi_train,
        y_multi_test,
        y_label_train,
        y_label_test,
    ) = train_test_split(
        prepared["X"],
        prepared["y_binary"],
        prepared["y_multiclass"],
        prepared["y_label"],
        test_size=test_size,
        random_state=random_state,
        stratify=prepared["y_label"],
    )

    test_fraction = len(X_test) / (len(X_train) + len(X_test))
    if abs(test_fraction - test_size) > 0.01:
        raise ValueError(
            f"Test fraction {test_fraction:.4f} is outside 1 point of {test_size:.2f}"
        )

    missing = [
        row
        for row in _representation(y_label_train, y_label_test)
        if not row["in_both_partitions"]
    ]
    if missing:
        raise ValueError(f"Granular labels missing from a random partition: {missing}")

    logger.info("Fitting baseline preprocessing on %s training rows", f"{len(X_train):,}")
    transformed = fit_transform_features(X_train, X_test, threshold=threshold)
    summary = _split_summary(
        "random_stratified",
        y_binary_train,
        y_binary_test,
        y_multi_train,
        y_multi_test,
        y_label_train,
        y_label_test,
        transformed,
    )
    summary["test_size"] = test_size
    summary["random_state"] = random_state
    summary["stratify"] = "granular Label"
    summary["test_fraction"] = round(float(test_fraction), 6)
    return {
        "summary": summary,
        "transformed": transformed,
        "y_binary_train": y_binary_train,
        "y_binary_test": y_binary_test,
        "y_multi_train": y_multi_train,
        "y_multi_test": y_multi_test,
        "y_label_train": y_label_train,
        "y_label_test": y_label_test,
    }


def run_day_split(
    prepared: dict[str, Any],
    threshold: float = CORRELATION_THRESHOLD,
) -> dict[str, Any]:
    """Train on Monday–Thursday and test on Friday. Preprocessing is fit on the train days."""
    if prepared["source_file"] is None:
        raise ValueError("Source_File is required for the day-based split")

    days = prepared["source_file"].map(collection_day)
    test_mask = days.eq("Friday").to_numpy()
    train_mask = ~test_mask
    if not train_mask.any() or not test_mask.any():
        raise ValueError("Day split produced an empty partition")

    logger.info(
        "Fitting day-split preprocessing on Monday–Thursday (%s rows)",
        f"{int(train_mask.sum()):,}",
    )
    transformed = fit_transform_features(
        prepared["X"].loc[train_mask],
        prepared["X"].loc[test_mask],
        threshold=threshold,
    )
    summary = _split_summary(
        "monday_thursday_train_friday_test",
        prepared["y_binary"].loc[train_mask],
        prepared["y_binary"].loc[test_mask],
        prepared["y_multiclass"].loc[train_mask],
        prepared["y_multiclass"].loc[test_mask],
        prepared["y_label"].loc[train_mask],
        prepared["y_label"].loc[test_mask],
        transformed,
    )
    summary["train_days"] = ["Monday", "Tuesday", "Wednesday", "Thursday"]
    summary["test_days"] = ["Friday"]
    summary["day_counts"] = {str(day): int(count) for day, count in days.value_counts().items()}
    return {
        "summary": summary,
        "transformed": transformed,
        "y_binary_train": prepared["y_binary"].loc[train_mask],
        "y_binary_test": prepared["y_binary"].loc[test_mask],
        "y_multi_train": prepared["y_multiclass"].loc[train_mask],
        "y_multi_test": prepared["y_multiclass"].loc[test_mask],
        "y_label_train": prepared["y_label"].loc[train_mask],
        "y_label_test": prepared["y_label"].loc[test_mask],
    }


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _print_split(title: str, summary: dict[str, Any]) -> None:
    print("\n" + "-" * 78)
    print(f"  {title}")
    print("-" * 78)
    print("Training shape:", tuple(summary["training_shape"]))
    print("Testing shape:", tuple(summary["testing_shape"]))
    print("\nTraining distribution (0 = BENIGN, 1 = ATTACK):")
    print(summary["binary_train_counts"])
    print("\nTesting distribution (0 = BENIGN, 1 = ATTACK):")
    print(summary["binary_test_counts"])
    print("\nCanonical attack groups:")
    for row in summary["multiclass_representation"]:
        flag = "both" if row["in_both_partitions"] else "ONE PARTITION ONLY"
        print(f"  {row['label']:<16} train {row['train']:>7,}   test {row['test']:>7,}   {flag}")
    print("\nRare granular labels:")
    for label, row in summary["rare_label_checks"].items():
        flag = "both" if row["in_both_partitions"] else "ONE PARTITION ONLY"
        print(f"  {label:<32} train {row['train']:>5,}   test {row['test']:>5,}   {flag}")
    train_total = sum(summary["binary_train_counts"].values())
    test_total = sum(summary["binary_test_counts"].values())
    if train_total != summary["training_shape"][0] or test_total != summary["testing_shape"][0]:
        raise ValueError("Label rows do not match the feature matrices")
    print("Features before correlation selection:", summary["features_before_selection"])
    print("Correlated features removed:", summary["correlated_features_removed"])
    print("Removed columns:", summary["redundant_features"])
    print("Final selected feature count:", len(summary["selected_features"]))


def _targets_from(bundle: dict[str, Any]) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    return (
        bundle["y_binary_train"],
        bundle["y_binary_test"],
        bundle["y_multi_train"],
        bundle["y_multi_test"],
        bundle["y_label_train"],
        bundle["y_label_test"],
    )


def _store_split(
    bundle: dict[str, Any],
    matrix_names: dict[str, str],
    target_names: dict[str, str],
    model_dir: Path,
) -> None:
    _save_matrices(PROCESSED_DATA_DIR, matrix_names, bundle["transformed"])
    _save_targets(PROCESSED_DATA_DIR, target_names, *_targets_from(bundle))
    _dump_transformers(model_dir, bundle["transformed"])
    _release_matrices(bundle["transformed"])
    for key in (
        "y_binary_train",
        "y_binary_test",
        "y_multi_train",
        "y_multi_test",
        "y_label_train",
        "y_label_test",
    ):
        bundle.pop(key, None)


def run_stage4(inspection: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute the Stage 4 pipeline and write the ML-ready artifacts."""
    started = time.perf_counter()
    ensure_directories()
    if inspection is None:
        inspection = run_feature_inspection()
    prepared = inspection["prepared"]

    print("\n" + "=" * 78)
    print("  TASK 4.7-4.8  TRAIN / TEST PIPELINE")
    print("=" * 78)
    print("Baseline split: 80% train / 20% test, random_state=42,")
    print("stratified on the granular CIC-IDS2017 label.")
    print("Day split: train Monday-Thursday, test Friday.")
    print("Imputer, variance filter, correlation screen, protocol encoder,")
    print("and RobustScaler are fit on training rows only.")

    random_bundle = run_random_split(prepared)
    _print_split("RANDOM STRATIFIED BASELINE", random_bundle["summary"])
    _store_split(
        random_bundle,
        {
            "X_train_scaled": "X_train.npy",
            "X_test_scaled": "X_test.npy",
            "X_train_unscaled": "X_train_unscaled.npy",
            "X_test_unscaled": "X_test_unscaled.npy",
        },
        {
            "y_train": "y_train.npy",
            "y_test": "y_test.npy",
            "y_train_multiclass": "y_train_multiclass.npy",
            "y_test_multiclass": "y_test_multiclass.npy",
            "y_train_label": "y_train_label.npy",
            "y_test_label": "y_test_label.npy",
        },
        MODELS_DIR,
    )

    day_bundle = run_day_split(prepared)
    _print_split("DAY SPLIT (MONDAY-THURSDAY -> FRIDAY)", day_bundle["summary"])
    _store_split(
        day_bundle,
        {
            "X_train_scaled": "X_train_day.npy",
            "X_test_scaled": "X_test_day.npy",
            "X_train_unscaled": "X_train_day_unscaled.npy",
            "X_test_unscaled": "X_test_day_unscaled.npy",
        },
        {
            "y_train": "y_train_day.npy",
            "y_test": "y_test_day.npy",
            "y_train_multiclass": "y_train_day_multiclass.npy",
            "y_test_multiclass": "y_test_day_multiclass.npy",
            "y_train_label": "y_train_day_label.npy",
            "y_test_label": "y_test_day_label.npy",
        },
        MODELS_DIR / "day_split",
    )

    random_summary = random_bundle["summary"]
    day_summary = day_bundle["summary"]
    baseline_features = set(random_summary["selected_features"])
    day_features = set(day_summary["selected_features"])
    answers = {
        "features_before_selection": random_summary["features_before_selection"],
        "constant_features_removed": len(prepared["constant_features_removed"]),
        "constant_features_removed_names": prepared["constant_features_removed"],
        "additional_zero_variance_removed_on_train": random_summary[
            "zero_variance_removed_on_train"
        ],
        "correlated_features_removed": random_summary["correlated_features_removed"],
        "training_shape": random_summary["training_shape"],
        "testing_shape": random_summary["testing_shape"],
        "nan_infinity_checks_passed": True,
    }
    report: dict[str, Any] = {
        "practical_assignment_answers": answers,
        "policy": {
            "identifiers_removed": prepared["identifiers_removed"],
            "identifiers_absent": prepared["identifiers_absent"],
            "port_columns_present": prepared["port_columns_present"],
            "port_columns_absent": prepared["port_columns_absent"],
            "leakage_columns_excluded": prepared["leakage_columns_excluded"],
            "constant_features_removed": prepared["constant_features_removed"],
            "original_feature_order": prepared["original_feature_order"],
            "correlation_threshold": CORRELATION_THRESHOLD,
            "scaler": "RobustScaler",
            "protocol_encoding": "OneHotEncoder fit on the training split",
            "protocol_dummies_excluded_from_correlation_screen": True,
            "binary_target": "Attack_Category != BENIGN",
            "multiclass_target": "canonical Attack_Category",
            "sentinel_policy": "Init Fwd Win Bytes = -1 is retained and scaled, not treated as missing",
        },
        "full_sample_diagnostic_pair_count": inspection["diagnostic_pair_count"],
        "full_sample_diagnostic_pairs": inspection["diagnostic_pairs"],
        "random_split": random_summary,
        "day_split": day_summary,
        "feature_list_differences": {
            "selected_only_in_random_split": sorted(baseline_features - day_features),
            "selected_only_in_day_split": sorted(day_features - baseline_features),
        },
        "outputs": {
            "X_train": str(PROCESSED_DATA_DIR / "X_train.npy"),
            "X_test": str(PROCESSED_DATA_DIR / "X_test.npy"),
            "y_train": str(PROCESSED_DATA_DIR / "y_train.npy"),
            "y_test": str(PROCESSED_DATA_DIR / "y_test.npy"),
            "y_train_multiclass": str(PROCESSED_DATA_DIR / "y_train_multiclass.npy"),
            "y_test_multiclass": str(PROCESSED_DATA_DIR / "y_test_multiclass.npy"),
            "X_train_unscaled": str(PROCESSED_DATA_DIR / "X_train_unscaled.npy"),
            "X_test_unscaled": str(PROCESSED_DATA_DIR / "X_test_unscaled.npy"),
            "X_train_day": str(PROCESSED_DATA_DIR / "X_train_day.npy"),
            "X_test_day": str(PROCESSED_DATA_DIR / "X_test_day.npy"),
            "models": str(MODELS_DIR),
            "day_split_models": str(MODELS_DIR / "day_split"),
        },
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    config_path = MODELS_DIR / "preprocessing_config.json"
    config_path.write_text(json.dumps(_json_ready(report), indent=2), encoding="utf-8")
    REPORT_PATH.write_text(json.dumps(_json_ready(report), indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print("  STAGE 4 RESULTS")
    print("=" * 78)
    print(f"1. Features before correlation selection : {answers['features_before_selection']}")
    print(f"2. Constant features removed             : {answers['constant_features_removed']}")
    print(f"3. Correlated features removed           : {answers['correlated_features_removed']}")
    print(f"4. Training dimensions                   : {tuple(answers['training_shape'])}")
    print(f"   Testing dimensions                    : {tuple(answers['testing_shape'])}")
    print(f"5. NaN and infinity checks               : PASSED")
    print(f"\nReport : {REPORT_PATH}")
    print(f"Config : {config_path}")
    print("=" * 78)
    return report


if __name__ == "__main__":
    run_stage4(run_feature_inspection())
