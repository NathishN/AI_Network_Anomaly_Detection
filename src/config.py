"""Centralized configuration, directory paths, and logging setup for the NIDS project."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Project root directory
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Data & artifact directories
RAW_DATA_DIR: Path = PROJECT_ROOT / "dataset"
DATA_DIR: Path = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
REPORTS_DIR: Path = DATA_DIR / "reports"
MODELS_DIR: Path = PROJECT_ROOT / "models"

# Reproducibility
RANDOM_SEED: int = 42

# Expected CIC-IDS2017 Parquet pattern
CIC_PARQUET_PATTERN: str = "*-no-metadata.parquet"

# API defaults (Module 9)
API_HOST: str = "127.0.0.1"
API_PORT: int = 8000


def ensure_directories() -> None:
    """Ensure all required output directories exist."""
    for directory in (PROCESSED_DATA_DIR, REPORTS_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a consistently formatted console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger
