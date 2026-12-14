"""Unit tests for Module 1: Environment Setup & Project Configuration."""

from src.config import (
    CIC_PARQUET_PATTERN,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    REPORTS_DIR,
    ensure_directories,
)
from src.verify_env import main as verify_env_main


def test_project_directories_and_dataset_exist() -> None:
    """Ensure required directories and CIC-IDS2017 Parquet files are accessible."""
    ensure_directories()
    assert PROJECT_ROOT.exists()
    assert RAW_DATA_DIR.exists()
    assert PROCESSED_DATA_DIR.exists()
    assert REPORTS_DIR.exists()
    assert MODELS_DIR.exists()

    parquet_files = list(RAW_DATA_DIR.glob(CIC_PARQUET_PATTERN))
    assert len(parquet_files) >= 8, f"Expected 8 CIC-IDS2017 parquet files, found {len(parquet_files)}"


def test_verify_env_passes() -> None:
    """Verify all required packages import cleanly."""
    assert verify_env_main() == 0
