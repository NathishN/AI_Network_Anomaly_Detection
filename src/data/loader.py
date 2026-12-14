"""Module 2: CIC-IDS2017 Dataset Collection, Schema Inspection, and Stratified Sampling.

Loads the 8 CIC-IDS2017 Parquet files (`*-no-metadata.parquet`), normalizes label
encoding artifacts, maps granular subtypes into the 8 canonical NIDS categories,
and builds a memory-efficient stratified sample (~406k flows) that keeps 100% of
all rare and medium-sized attack classes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import (
    CIC_PARQUET_PATTERN,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
    REPORTS_DIR,
    ensure_directories,
    get_logger,
)

logger = get_logger("src.data.loader")

SAMPLED_PARQUET_PATH: Path = PROCESSED_DATA_DIR / "cic_ids2017_sampled.parquet"
MANIFEST_JSON_PATH: Path = REPORTS_DIR / "module2_dataset_manifest.json"

# Normalize broken UTF-8 replacement characters (\ufffd) in CIC-IDS2017 Web Attack labels
RAW_LABEL_CLEAN_MAP: dict[str, str] = {
    "Benign": "Benign",
    "BENIGN": "Benign",
    "DoS Hulk": "DoS Hulk",
    "DoS GoldenEye": "DoS GoldenEye",
    "DoS slowloris": "DoS slowloris",
    "DoS Slowhttptest": "DoS Slowhttptest",
    "Heartbleed": "Heartbleed",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "Bot": "Bot",
    "FTP-Patator": "FTP-Patator",
    "SSH-Patator": "SSH-Patator",
    "Infiltration": "Infiltration",
    "Web Attack \ufffd Brute Force": "Web Attack - Brute Force",
    "Web Attack - Brute Force": "Web Attack - Brute Force",
    "Web Attack \ufffd XSS": "Web Attack - XSS",
    "Web Attack - XSS": "Web Attack - XSS",
    "Web Attack \ufffd Sql Injection": "Web Attack - SQL Injection",
    "Web Attack - Sql Injection": "Web Attack - SQL Injection",
    "Web Attack - SQL Injection": "Web Attack - SQL Injection",
}

# Map all 15 granular CIC-IDS2017 labels into the 8 canonical project categories
ATTACK_CATEGORY_MAP: dict[str, str] = {
    "Benign": "BENIGN",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "Heartbleed": "DoS",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "Bot": "Bot",
    "FTP-Patator": "Brute Force",
    "SSH-Patator": "Brute Force",
    "Web Attack - Brute Force": "Web Attack",
    "Web Attack - XSS": "Web Attack",
    "Web Attack - SQL Injection": "Web Attack",
    "Infiltration": "Infiltration",
}

# Logical grouping of the 77 CIC-IDS2017 behavioral flow features for cybersecurity understanding
FEATURE_GROUPS: dict[str, list[str]] = {
    "Basic Flow & Protocol": [
        "Protocol",
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
        "Fwd Packets Length Total",
        "Bwd Packets Length Total",
        "Down/Up Ratio",
    ],
    "Packet Length Statistics": [
        "Fwd Packet Length Max",
        "Fwd Packet Length Min",
        "Fwd Packet Length Mean",
        "Fwd Packet Length Std",
        "Bwd Packet Length Max",
        "Bwd Packet Length Min",
        "Bwd Packet Length Mean",
        "Bwd Packet Length Std",
        "Packet Length Min",
        "Packet Length Max",
        "Packet Length Mean",
        "Packet Length Std",
        "Packet Length Variance",
        "Avg Packet Size",
        "Avg Fwd Segment Size",
        "Avg Bwd Segment Size",
    ],
    "Flow Throughput & Rates": [
        "Flow Bytes/s",
        "Flow Packets/s",
        "Fwd Packets/s",
        "Bwd Packets/s",
    ],
    "Inter-Arrival Times (IAT)": [
        "Flow IAT Mean",
        "Flow IAT Std",
        "Flow IAT Max",
        "Flow IAT Min",
        "Fwd IAT Total",
        "Fwd IAT Mean",
        "Fwd IAT Std",
        "Fwd IAT Max",
        "Fwd IAT Min",
        "Bwd IAT Total",
        "Bwd IAT Mean",
        "Bwd IAT Std",
        "Bwd IAT Max",
        "Bwd IAT Min",
    ],
    "TCP Flags & Header Metrics": [
        "Fwd PSH Flags",
        "Bwd PSH Flags",
        "Fwd URG Flags",
        "Bwd URG Flags",
        "FIN Flag Count",
        "SYN Flag Count",
        "RST Flag Count",
        "PSH Flag Count",
        "ACK Flag Count",
        "URG Flag Count",
        "CWE Flag Count",
        "ECE Flag Count",
        "Fwd Header Length",
        "Bwd Header Length",
    ],
    "Subflow, Bulk & TCP Window": [
        "Fwd Avg Bytes/Bulk",
        "Fwd Avg Packets/Bulk",
        "Fwd Avg Bulk Rate",
        "Bwd Avg Bytes/Bulk",
        "Bwd Avg Packets/Bulk",
        "Bwd Avg Bulk Rate",
        "Subflow Fwd Packets",
        "Subflow Fwd Bytes",
        "Subflow Bwd Packets",
        "Subflow Bwd Bytes",
        "Init Fwd Win Bytes",
        "Init Bwd Win Bytes",
        "Fwd Act Data Packets",
        "Fwd Seg Size Min",
    ],
    "Active & Idle Burst Timing": [
        "Active Mean",
        "Active Std",
        "Active Max",
        "Active Min",
        "Idle Mean",
        "Idle Std",
        "Idle Max",
        "Idle Min",
    ],
}


def normalize_raw_label(label: str) -> str:
    """Clean raw CIC-IDS2017 label strings (strip whitespace and fix encoding glitches)."""
    cleaned = str(label).strip()
    if cleaned in RAW_LABEL_CLEAN_MAP:
        return RAW_LABEL_CLEAN_MAP[cleaned]
    # Fallback if replacement char appears in another variant
    fallback = cleaned.replace("\ufffd", "-").replace("  ", " ")
    return RAW_LABEL_CLEAN_MAP.get(fallback, fallback)


def map_attack_category(clean_label: str) -> str:
    """Map a normalized granular CIC-IDS2017 label to one of the 8 canonical categories."""
    if clean_label not in ATTACK_CATEGORY_MAP:
        raise KeyError(f"Unrecognized CIC-IDS2017 label: {clean_label!r}")
    return ATTACK_CATEGORY_MAP[clean_label]


def list_cic_parquet_files(raw_dir: Path = RAW_DATA_DIR) -> list[Path]:
    """Return sorted list of CIC-IDS2017 Parquet files in `raw_dir`."""
    files = sorted(raw_dir.glob(CIC_PARQUET_PATTERN))
    if not files:
        raise FileNotFoundError(
            f"No CIC-IDS2017 Parquet files matching '{CIC_PARQUET_PATTERN}' found in {raw_dir}"
        )
    return files


def inspect_dataset_catalog(raw_dir: Path = RAW_DATA_DIR) -> dict[str, Any]:
    """Scan all CIC-IDS2017 Parquet files for schema consistency and exact label counts."""
    files = list_cic_parquet_files(raw_dir)
    reference_schema = pq.read_schema(files[0])
    column_names = list(reference_schema.names)
    feature_columns = [c for c in column_names if c != "Label"]

    file_summaries: list[dict[str, Any]] = []
    global_raw_counts: dict[str, int] = {}
    global_category_counts: dict[str, int] = {}
    total_rows = 0

    for fp in files:
        schema = pq.read_schema(fp)
        if list(schema.names) != column_names:
            raise ValueError(f"Schema mismatch in {fp.name}: expected {len(column_names)} columns")

        meta = pq.read_metadata(fp)
        num_rows = meta.num_rows
        total_rows += num_rows

        label_series = pd.read_parquet(fp, columns=["Label"])["Label"].astype(str)
        cleaned_labels = label_series.map(normalize_raw_label)
        val_counts = cleaned_labels.value_counts().to_dict()

        file_raw_counts: dict[str, int] = {}
        for lbl, cnt in val_counts.items():
            count_int = int(cnt)
            file_raw_counts[lbl] = count_int
            global_raw_counts[lbl] = global_raw_counts.get(lbl, 0) + count_int
            cat = map_attack_category(lbl)
            global_category_counts[cat] = global_category_counts.get(cat, 0) + count_int

        file_summaries.append(
            {
                "file_name": fp.name,
                "size_mb": round(fp.stat().st_size / (1024 * 1024), 2),
                "num_rows": int(num_rows),
                "labels": file_raw_counts,
            }
        )

    return {
        "total_files": len(files),
        "total_rows": total_rows,
        "num_columns": len(column_names),
        "num_features": len(feature_columns),
        "feature_columns": feature_columns,
        "feature_dtypes": {field.name: str(field.type) for field in reference_schema if field.name != "Label"},
        "files": file_summaries,
        "global_raw_label_counts": dict(
            sorted(global_raw_counts.items(), key=lambda kv: kv[1], reverse=True)
        ),
        "global_category_counts": dict(
            sorted(global_category_counts.items(), key=lambda kv: kv[1], reverse=True)
        ),
    }


def build_stratified_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    benign_sample_size: int = 250_000,
    max_samples_per_attack_label: int = 60_000,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Build a rare-attack-preserving stratified sample across all 8 CIC-IDS2017 Parquet files.

    Sampling strategy:
    - Benign flows (~1.98M total) are sampled proportionally across all 8 capture files
      (Monday through Friday) up to `benign_sample_size` so weekday traffic diversity is kept.
    - Every attack subtype with <= `max_samples_per_attack_label` rows is kept at **100%**
      (preserving rare attacks like Infiltration, SQL Injection, XSS, Heartbleed, Botnet, PortScan).
    - Huge flood subtypes (DoS Hulk, DDoS) are capped at `max_samples_per_attack_label`
      so training remains fast while still giving dozens of thousands of examples.
    """
    catalog = inspect_dataset_catalog(raw_dir)
    files = list_cic_parquet_files(raw_dir)
    total_benign = catalog["global_raw_label_counts"].get("Benign", 0)
    benign_fraction = min(1.0, benign_sample_size / max(total_benign, 1))

    rng = np.random.default_rng(seed)
    sampled_chunks: list[pd.DataFrame] = []

    for idx, fp in enumerate(files):
        file_seed = int(rng.integers(0, 2**31 - 1))
        df = pd.read_parquet(fp)
        df["Label"] = df["Label"].astype(str).map(normalize_raw_label)

        file_parts: list[pd.DataFrame] = []
        for label_name, group in df.groupby("Label", observed=True):
            n_rows = len(group)
            if label_name == "Benign":
                target_n = min(n_rows, max(1, int(round(n_rows * benign_fraction))))
            else:
                # Attack labels appear primarily in their dedicated capture day file;
                # keep 100% if <= cap, else sample down to cap.
                target_n = min(n_rows, max_samples_per_attack_label)

            if target_n < n_rows:
                sampled_group = group.sample(n=target_n, random_state=file_seed + idx)
            else:
                sampled_group = group

            file_parts.append(sampled_group)

        file_df = pd.concat(file_parts, ignore_index=True)
        file_df["Source_File"] = fp.name
        sampled_chunks.append(file_df)
        logger.info(
            "Loaded %-42s -> kept %7d / %7d flows",
            fp.name,
            len(file_df),
            len(df),
        )

    combined = pd.concat(sampled_chunks, ignore_index=True)
    combined["Attack_Category"] = combined["Label"].map(map_attack_category).astype("category")
    combined["Is_Attack"] = (combined["Attack_Category"] != "BENIGN").astype(np.int8)
    combined["Label"] = combined["Label"].astype("category")
    combined["Source_File"] = combined["Source_File"].astype("category")

    # Deterministic shuffle so capture days aren't stacked sequentially
    combined = combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return combined


def run_module2_pipeline(
    benign_sample_size: int = 250_000,
    max_samples_per_attack_label: int = 60_000,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Execute Module 2 end-to-end: catalog full dataset, build stratified sample, and persist."""
    ensure_directories()

    logger.info("Scanning CIC-IDS2017 Parquet catalog in %s ...", RAW_DATA_DIR)
    catalog = inspect_dataset_catalog(RAW_DATA_DIR)

    logger.info(
        "Building stratified sample (benign_target=%d, max_per_attack=%d) ...",
        benign_sample_size,
        max_samples_per_attack_label,
    )
    sampled_df = build_stratified_dataset(
        raw_dir=RAW_DATA_DIR,
        benign_sample_size=benign_sample_size,
        max_samples_per_attack_label=max_samples_per_attack_label,
        seed=RANDOM_SEED,
    )

    sampled_raw_counts = {
        str(k): int(v) for k, v in sampled_df["Label"].value_counts().items()
    }
    sampled_cat_counts = {
        str(k): int(v) for k, v in sampled_df["Attack_Category"].value_counts().items()
    }

    catalog["sampled_summary"] = {
        "output_parquet": str(SAMPLED_PARQUET_PATH),
        "sampled_rows": int(len(sampled_df)),
        "benign_sample_target": benign_sample_size,
        "max_samples_per_attack_label": max_samples_per_attack_label,
        "sampled_raw_label_counts": sampled_raw_counts,
        "sampled_category_counts": sampled_cat_counts,
    }

    sampled_df.to_parquet(SAMPLED_PARQUET_PATH, index=False)
    MANIFEST_JSON_PATH.write_text(json.dumps(catalog, indent=2), encoding="utf-8")

    print("\n" + "=" * 76)
    print("  MODULE 2: CIC-IDS2017 DATASET COLLECTION & STRATIFIED SAMPLING REPORT")
    print("=" * 76)
    print(f"Full Dataset Files   : {catalog['total_files']} Parquet files")
    print(f"Full Dataset Flows   : {catalog['total_rows']:,} rows")
    print(f"Flow Feature Columns : {catalog['num_features']} numeric behavioral features + Label")
    print(f"Stratified Sample    : {len(sampled_df):,} rows -> {SAMPLED_PARQUET_PATH.name}")
    print("-" * 76)
    print(f"{'Canonical Category':<18} | {'Full Dataset':>14} | {'Sampled':>12} | {'Retention':>10}")
    print("-" * 76)
    for cat, full_cnt in catalog["global_category_counts"].items():
        samp_cnt = sampled_cat_counts.get(cat, 0)
        pct = (samp_cnt / full_cnt * 100.0) if full_cnt else 0.0
        print(f"{cat:<18} | {full_cnt:>14,} | {samp_cnt:>12,} | {pct:>9.2f}%")

    print("-" * 76)
    print("Granular Attack Subtype Retention (Rare-Attack Check):")
    for lbl, full_cnt in catalog["global_raw_label_counts"].items():
        samp_cnt = sampled_raw_counts.get(lbl, 0)
        pct = (samp_cnt / full_cnt * 100.0) if full_cnt else 0.0
        print(f"  - {lbl:<28} : {samp_cnt:>9,} / {full_cnt:>10,} ({pct:6.2f}%)")
    print("=" * 76)

    return catalog, sampled_df


if __name__ == "__main__":
    run_module2_pipeline()
