"""Environment verification script for Module 1."""

from __future__ import annotations

import importlib
import platform
import sys
from pathlib import Path

from src.config import (
    CIC_PARQUET_PATTERN,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    REPORTS_DIR,
    ensure_directories,
)

REQUIRED_PACKAGES: list[tuple[str, str]] = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("pyarrow", "pyarrow"),
    ("scikit-learn", "sklearn"),
    ("joblib", "joblib"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("pydantic", "pydantic"),
    ("streamlit", "streamlit"),
    ("requests", "requests"),
    ("scapy", "scapy"),
    ("psutil", "psutil"),
]


def check_npcap_windows() -> bool:
    """Check if Npcap / WinPcap DLLs are present on Windows for raw packet sniffing."""
    npcap_dir = Path(r"C:\Windows\System32\Npcap")
    wpcap_dll = Path(r"C:\Windows\System32\wpcap.dll")
    return npcap_dir.exists() or wpcap_dll.exists()


def main() -> int:
    ensure_directories()

    print("=" * 68)
    print("  MODULE 1: NIDS ENVIRONMENT & PROJECT STRUCTURE VERIFICATION")
    print("=" * 68)
    print(f"OS / Platform   : {platform.system()} {platform.release()} ({platform.version()})")
    print(f"Python Version  : {sys.version.split()[0]}")
    print(f"Python Path     : {sys.executable}")
    in_venv = sys.prefix != sys.base_prefix
    print(f"Virtual Env     : {'ACTIVE' if in_venv else 'NOT ACTIVE'} ({sys.prefix})")
    print(f"Project Root    : {PROJECT_ROOT}")
    print("-" * 68)

    print("1. Directory Layout:")
    for label, path in [
        ("Raw Dataset   ", RAW_DATA_DIR),
        ("Processed Data", PROCESSED_DATA_DIR),
        ("Reports / EDA ", REPORTS_DIR),
        ("Saved Models  ", MODELS_DIR),
    ]:
        status = "OK" if path.exists() else "MISSING"
        print(f"   [{status}] {label} -> {path}")

    print("-" * 68)
    print("2. Python Dependencies:")
    missing: list[str] = []
    for display_name, import_name in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(import_name)
            version = getattr(mod, "__version__", "installed")
            print(f"   [OK] {display_name:<15} v{version}")
        except ImportError:
            print(f"   [MISSING] {display_name}")
            missing.append(display_name)

    print("-" * 68)
    print("3. Windows Packet Capture Driver (Module 8):")
    has_npcap = check_npcap_windows()
    if has_npcap:
        print("   [OK] Npcap detected -> Live Scapy packet sniffing + Replay fallback supported.")
    else:
        print("   [INFO] Npcap not detected -> Replay simulator + psutil socket monitor ready")
        print("          (Install Npcap from https://npcap.com later if you want raw L2/L3 sniffing).")

    print("-" * 68)
    parquet_files = sorted(RAW_DATA_DIR.glob(CIC_PARQUET_PATTERN))
    print(f"4. CIC-IDS2017 Parquet Files Detected ({len(parquet_files)} files):")
    for pf in parquet_files:
        size_mb = pf.stat().st_size / (1024 * 1024)
        print(f"   - {pf.name:<42} ({size_mb:6.2f} MB)")

    print("=" * 68)
    if missing:
        print(f"VERIFICATION FAILED: Missing packages: {', '.join(missing)}")
        return 1

    print("VERIFICATION PASSED: Module 1 environment is ready!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
