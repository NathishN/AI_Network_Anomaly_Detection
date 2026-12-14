"""Unit tests for Module 2: CIC-IDS2017 Dataset Collection & Stratified Loader."""

from __future__ import annotations

import pandas as pd

from src.data.loader import (
    ATTACK_CATEGORY_MAP,
    FEATURE_GROUPS,
    MANIFEST_JSON_PATH,
    SAMPLED_PARQUET_PATH,
    inspect_dataset_catalog,
    map_attack_category,
    normalize_raw_label,
)


def test_label_normalization_and_category_mapping() -> None:
    """Ensure malformed UTF-8 Web Attack labels normalize cleanly into canonical categories."""
    assert normalize_raw_label("Web Attack \ufffd XSS") == "Web Attack - XSS"
    assert normalize_raw_label("Web Attack \ufffd Sql Injection") == "Web Attack - SQL Injection"
    assert normalize_raw_label("Web Attack \ufffd Brute Force") == "Web Attack - Brute Force"

    assert map_attack_category("Web Attack - SQL Injection") == "Web Attack"
    assert map_attack_category("FTP-Patator") == "Brute Force"
    assert map_attack_category("DoS Hulk") == "DoS"
    assert map_attack_category("Benign") == "BENIGN"
    assert set(ATTACK_CATEGORY_MAP.values()) == {
        "BENIGN",
        "DoS",
        "DDoS",
        "PortScan",
        "Bot",
        "Brute Force",
        "Web Attack",
        "Infiltration",
    }


def test_feature_groups_cover_all_77_features() -> None:
    """Verify our documented feature taxonomy accounts for every numeric column in CIC-IDS2017."""
    catalog = inspect_dataset_catalog()
    assert catalog["total_files"] == 8
    assert catalog["total_rows"] == 2_313_810
    assert catalog["num_features"] == 77

    grouped_cols = [col for cols in FEATURE_GROUPS.values() for col in cols]
    assert len(grouped_cols) == 77
    assert set(grouped_cols) == set(catalog["feature_columns"])


def test_sampled_parquet_artifact_integrity() -> None:
    """Verify the generated stratified sample exists, preserves 100% of rare attacks, and has 8 classes."""
    assert SAMPLED_PARQUET_PATH.exists(), "Run `python -m src.data.loader` first"
    assert MANIFEST_JSON_PATH.exists()

    df = pd.read_parquet(SAMPLED_PARQUET_PATH)
    assert 300_000 <= len(df) <= 500_000

    # All 8 canonical categories must be present
    assert set(df["Attack_Category"].unique()) == {
        "BENIGN",
        "DoS",
        "DDoS",
        "PortScan",
        "Bot",
        "Brute Force",
        "Web Attack",
        "Infiltration",
    }

    # Rare attacks must have 100% retention
    label_counts = df["Label"].value_counts().to_dict()
    assert label_counts["Infiltration"] == 36
    assert label_counts["Web Attack - SQL Injection"] == 21
    assert label_counts["Heartbleed"] == 11
    assert label_counts["Bot"] == 1_437
    assert label_counts["PortScan"] == 1_956
