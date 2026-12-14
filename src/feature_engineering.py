"""Stage 4, Tasks 4.1–4.6: feature inspection and selection helpers.

The cleaned CIC-IDS2017 extract stores flow measurements as int8/int16/int32/float32,
keeps Protocol as a numeric code (0, 6, 17), and has no Flow ID, IP, port, or timestamp
columns. Label, Attack_Category, Is_Attack, and Source_File are targets or metadata.

Run:
  .\\.venv\\Scripts\\python.exe -m src.feature_engineering
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR, get_logger
from src.data.loader import map_attack_category

logger = get_logger("src.feature_engineering")

CLEANED_PARQUET_PATH: Path = PROCESSED_DATA_DIR / "cic_ids2017_cleaned.parquet"

# Stage 3 zero-variance columns. A listed name is removed only after we confirm
# it is still constant, so a future extract that actually varies is kept.
CONSTANT_FEATURES: list[str] = [
    "Bwd PSH Flags",
    "Bwd URG Flags",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
]

# Unique flow keys and capture time. Ports and Protocol are not in this list:
# ports describe the service, and Protocol separates TCP, UDP, and HOPOPT.
IDENTIFIER_COLUMNS: list[str] = [
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Timestamp",
]

PORT_COLUMNS: list[str] = [
    "Source Port",
    "Destination Port",
]

# Targets and capture metadata. Is_Attack is the binary label; leaving it in X
# would make every later model look perfect.
LEAKAGE_COLUMNS: list[str] = [
    "Label",
    "Attack_Category",
    "Is_Attack",
    "Source_File",
]

CORRELATION_THRESHOLD: float = 0.95

COLLECTION_DAYS: tuple[str, ...] = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
)

# IANA protocol numbers present in this CIC-IDS2017 extract.
PROTOCOL_NAMES: dict[int, str] = {
    0: "HOPOPT",
    6: "TCP",
    17: "UDP",
}


def load_cleaned_dataset(path: Path = CLEANED_PARQUET_PATH) -> pd.DataFrame:
    """Load the Stage 3 cleaned Parquet file and strip column whitespace."""
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {path}. Run `python -m src.eda` first."
        )
    logger.info("Loading cleaned dataset from %s", path)
    df = pd.read_parquet(path)
    df.columns = df.columns.str.strip()
    return df


def collection_day(source_file: str) -> str:
    """Return the CIC-IDS2017 capture day encoded in a source-file name."""
    name = str(source_file)
    for day in COLLECTION_DAYS:
        if day in name:
            return day
    raise ValueError(f"Cannot infer a collection day from source file {source_file!r}")


def correlation_screening(
    data: pd.DataFrame,
    threshold: float = CORRELATION_THRESHOLD,
) -> tuple[list[str], list[tuple[str, str, float]]]:
    """Return redundant columns and the high-correlation pairs that justify them.

    The drop rule is the deterministic greedy screen from the Stage 4 baseline:
    in column order, drop a feature when its absolute Pearson correlation with
    any earlier feature is at least `threshold`. Pearson correlation only sees
    linear redundancy.
    """
    if data.shape[1] == 0:
        return [], []

    corr = data.corr()
    columns = corr.columns.tolist()
    values = corr.to_numpy(dtype=float)
    abs_values = np.abs(values)

    pairs: list[tuple[str, str, float]] = []
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            r_value = float(values[i, j])
            if np.isfinite(r_value) and abs(r_value) >= threshold:
                pairs.append((columns[i], columns[j], r_value))
    pairs.sort(key=lambda item: (-abs(item[2]), item[0], item[1]))

    to_drop: list[str] = []
    for j, column in enumerate(columns):
        earlier = abs_values[:j, j]
        finite = earlier[np.isfinite(earlier)]
        if finite.size and float(finite.max()) >= threshold:
            to_drop.append(column)
    return to_drop, pairs


def select_redundant_features(
    data: pd.DataFrame,
    threshold: float = CORRELATION_THRESHOLD,
) -> list[str]:
    """Return columns to drop under the greedy |r| >= threshold rule."""
    to_drop, _pairs = correlation_screening(data, threshold=threshold)
    return to_drop


def find_high_correlation_pairs(
    data: pd.DataFrame,
    threshold: float = CORRELATION_THRESHOLD,
) -> list[tuple[str, str, float]]:
    """Return (feature_a, feature_b, r) pairs with |r| >= threshold."""
    _to_drop, pairs = correlation_screening(data, threshold=threshold)
    return pairs


def _series_as_str(series: pd.Series) -> pd.Series:
    """Convert labels to plain strings so category codes are never saved."""
    return pd.Series(series.astype(str).to_numpy(), index=series.index, dtype="object")


def prepare_learning_frame(df: pd.DataFrame) -> dict[str, Any]:
    """Separate targets from model features and apply the identifier/constant policy.

    Binary labels use the canonical Attack_Category. The raw Label values are
    granular names such as ``Benign`` and ``DoS Hulk``, so comparing Label to
    the string ``BENIGN`` would mark every row as an attack.
    """
    frame = df.copy()
    frame.columns = frame.columns.str.strip()

    if "Attack_Category" in frame.columns:
        y_multiclass = _series_as_str(frame["Attack_Category"])
    elif "Label" in frame.columns:
        y_multiclass = _series_as_str(frame["Label"]).map(map_attack_category)
    else:
        raise ValueError("Label column not found")

    y_label = (
        _series_as_str(frame["Label"]) if "Label" in frame.columns else y_multiclass.copy()
    )
    y_binary = (y_multiclass != "BENIGN").astype(np.int8)
    y_binary.index = frame.index

    if "Is_Attack" in frame.columns:
        recorded = frame["Is_Attack"].to_numpy(dtype=np.int8)
        if not np.array_equal(recorded, y_binary.to_numpy(dtype=np.int8)):
            raise ValueError("Is_Attack does not match Attack_Category != BENIGN")

    source_file = (
        _series_as_str(frame["Source_File"]) if "Source_File" in frame.columns else None
    )
    if source_file is not None:
        source_file.map(collection_day)

    constant_counts = {
        column: int(frame[column].nunique(dropna=False))
        for column in CONSTANT_FEATURES
        if column in frame.columns
    }
    constants_removed = [column for column, count in constant_counts.items() if count <= 1]
    constants_kept = [column for column, count in constant_counts.items() if count > 1]

    identifiers_removed = [column for column in IDENTIFIER_COLUMNS if column in frame.columns]
    identifiers_absent = [column for column in IDENTIFIER_COLUMNS if column not in frame.columns]
    ports_present = [column for column in PORT_COLUMNS if column in frame.columns]
    ports_absent = [column for column in PORT_COLUMNS if column not in frame.columns]
    leakage_excluded = [column for column in LEAKAGE_COLUMNS if column in frame.columns]

    drop_columns = set(constants_removed) | set(identifiers_removed) | set(leakage_excluded)
    feature_columns = [column for column in frame.columns if column not in drop_columns]
    features = frame.loc[:, feature_columns].copy()

    unexpected = [
        column
        for column in features.select_dtypes(include=["object", "category"]).columns
        if column != "Protocol"
    ]
    if unexpected:
        raise ValueError(
            "Unexpected categorical columns would be encoded without a train-only "
            f"policy: {unexpected}"
        )

    features = features.reset_index(drop=True)
    y_binary = y_binary.reset_index(drop=True)
    y_multiclass = y_multiclass.reset_index(drop=True)
    y_label = y_label.reset_index(drop=True)
    if source_file is not None:
        source_file = source_file.reset_index(drop=True)

    return {
        "X": features,
        "y_binary": y_binary,
        "y_multiclass": y_multiclass,
        "y_label": y_label,
        "source_file": source_file,
        "constant_feature_nunique": constant_counts,
        "constant_features_removed": constants_removed,
        "constant_features_not_actually_constant": constants_kept,
        "identifiers_removed": identifiers_removed,
        "identifiers_absent": identifiers_absent,
        "port_columns_present": ports_present,
        "port_columns_absent": ports_absent,
        "leakage_columns_excluded": leakage_excluded,
        "original_feature_order": feature_columns,
    }


def _count_map(series: pd.Series) -> dict[str, int]:
    return {str(label): int(count) for label, count in series.value_counts().items()}


def run_feature_inspection(
    df: pd.DataFrame | None = None,
    threshold: float = CORRELATION_THRESHOLD,
) -> dict[str, Any]:
    """Print Tasks 4.1–4.5 diagnostics and return the prepared learning frame.

    The correlation pairs printed here describe the full cleaned sample. They are
    a diagnostic only. The saved train/test matrices screen correlation on the
    training split.
    """
    if df is None:
        df = load_cleaned_dataset()

    print("\n" + "=" * 78)
    print("  STAGE 4: FEATURE INSPECTION (CIC-IDS2017)")
    print("=" * 78)
    print("Dataset loaded successfully")
    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nData types:")
    print(df.dtypes.value_counts().to_string())

    numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = df.select_dtypes(include=["object", "category"]).columns.tolist()
    int64_float64 = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

    print(f"\nNumerical columns: {len(numeric_columns)}")
    print(f"Categorical columns: {len(categorical_columns)} -> {categorical_columns}")
    print(
        "Numeric inventory includes int8, int16, int32, and float32 flow features "
        f"as well as int64/float64 ({len(int64_float64)} columns)."
    )

    prepared = prepare_learning_frame(df)
    print("\n" + "-" * 78)
    print("  TASK 4.2  CONSTANT FEATURES")
    print("-" * 78)
    for column, count in prepared["constant_feature_nunique"].items():
        print(f"{column} {count}")
    print("Constant features removed")
    print("Removed:", prepared["constant_features_removed"])
    print("Remaining model columns:", prepared["X"].shape[1])

    print("\n" + "-" * 78)
    print("  TASK 4.3  IDENTIFIERS AND PORT POLICY")
    print("-" * 78)
    print("Identifier columns removed:", prepared["identifiers_removed"] or "none present")
    print("Identifier columns absent from this extract:", prepared["identifiers_absent"])
    print("Port columns retained:", prepared["port_columns_present"] or "none present")
    print("Port columns absent from this extract:", prepared["port_columns_absent"])
    print("Target and metadata columns excluded from X:", prepared["leakage_columns_excluded"])

    if "Protocol" in prepared["X"].columns:
        print("\n" + "-" * 78)
        print("  TASK 4.5  PROTOCOL (NOMINAL CODE, ENCODED AFTER THE SPLIT)")
        print("-" * 78)
        protocol_counts = _count_map(prepared["X"]["Protocol"])
        print("Protocol dtype:", prepared["X"]["Protocol"].dtype)
        print("Protocol value counts:", protocol_counts)
        for code, count in protocol_counts.items():
            name = PROTOCOL_NAMES.get(int(float(code)), "unlisted IANA code")
            print(f"  {code} = {name}: {count}")
        print("One-hot columns are fit on the training split inside the feature pipeline.")

    print("\n" + "-" * 78)
    print(
        f"  TASK 4.4  FULL-SAMPLE CORRELATION DIAGNOSTIC (|r| >= {threshold:.2f})"
    )
    print("-" * 78)
    print(
        "These pairs describe the cleaned sample. "
        "Feature drops saved for modeling are calculated from training rows only."
    )
    diagnostic_frame = prepared["X"].select_dtypes(include=np.number)
    _dropped, pairs = correlation_screening(diagnostic_frame, threshold=threshold)
    print("Highly correlated pairs:")
    for feature_a, feature_b, r_value in pairs:
        print(f"({feature_a!r}, {feature_b!r}, {r_value:.6f})")
    print("Total pairs:", len(pairs))

    print("\nScaling decision: RobustScaler is fit on the training split for the")
    print("saved baseline matrices. An unscaled copy is also saved for tree models.")
    print("=" * 78)

    return {
        "prepared": prepared,
        "shape": tuple(int(v) for v in df.shape),
        "numeric_column_count": len(numeric_columns),
        "categorical_columns": categorical_columns,
        "diagnostic_pairs": [
            {"feature_a": a, "feature_b": b, "correlation": round(r_value, 6)}
            for a, b, r_value in pairs
        ],
        "diagnostic_pair_count": len(pairs),
        "diagnostic_redundant_count": len(_dropped),
    }


if __name__ == "__main__":
    run_feature_inspection()
