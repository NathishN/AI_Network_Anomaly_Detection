"""Stage 8: inspect the cleaned CIC-IDS2017 labels before multiclass training.

Run:
  .\\.venv\\Scripts\\python.exe -m src.inspect_multiclass_labels
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

possible_paths = [
    ROOT / "data" / "processed" / "cic_ids2017_cleaned.parquet",
    ROOT / "dataset" / "processed" / "cic_ids2017_cleaned.parquet",
]

DATA_PATH = next((path for path in possible_paths if path.exists()), None)

if DATA_PATH is None:
    raise FileNotFoundError("Cleaned CIC-IDS2017 Parquet dataset not found.")

df = pd.read_parquet(DATA_PATH)
df.columns = df.columns.str.strip()

print("Dataset path:", DATA_PATH)
print("Dataset shape:", df.shape)

print("\nAvailable columns:")
print(df.columns.tolist())

if "Label" not in df.columns:
    raise ValueError("Label column not found.")

print("\nOriginal labels:")
print(df["Label"].value_counts(dropna=False).to_string())

print("\nNumber of unique labels:")
print(df["Label"].nunique(dropna=False))

print("\nRow count equals 403,524:", len(df) == 403_524)

if "Attack_Category" in df.columns:
    print("\nCanonical attack categories:")
    print(df["Attack_Category"].value_counts(dropna=False).to_string())
    print("\nNumber of canonical categories:")
    print(df["Attack_Category"].nunique(dropna=False))

# Task 2: Verify exact split alignment with saved Stage 4 matrices
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

x_train_path = PROCESSED_DIR / "X_train_unscaled.npy"
x_test_path = PROCESSED_DIR / "X_test_unscaled.npy"
y_train_bin_path = PROCESSED_DIR / "y_train.npy"
y_test_bin_path = PROCESSED_DIR / "y_test.npy"
y_train_mc_path = PROCESSED_DIR / "y_train_multiclass.npy"
y_test_mc_path = PROCESSED_DIR / "y_test_multiclass.npy"
selected_feat_path = MODELS_DIR / "selected_features.pkl"

if all(
    p.exists()
    for p in (
        x_train_path,
        x_test_path,
        y_train_bin_path,
        y_test_bin_path,
        y_train_mc_path,
        y_test_mc_path,
        selected_feat_path,
    )
):
    import joblib
    import numpy as np
    from sklearn.model_selection import train_test_split

    X_train_unscaled = np.load(x_train_path)
    X_test_unscaled = np.load(x_test_path)
    y_train_bin = np.load(y_train_bin_path)
    y_test_bin = np.load(y_test_bin_path)
    y_train_mc = np.load(y_train_mc_path)
    y_test_mc = np.load(y_test_mc_path)
    selected_features: list[str] = joblib.load(selected_feat_path)

    # Reconstruct Stage 4 split (src/feature_pipeline.py stratified on granular Label!)
    y_label_str = df["Label"].astype(str).to_numpy()
    y_cat_str = df["Attack_Category"].astype(str).to_numpy()
    y_bin_arr = (y_cat_str != "BENIGN").astype(np.int8)

    numeric_selected = [col for col in selected_features if col in df.columns]
    numeric_idx = [selected_features.index(col) for col in numeric_selected]

    (
        X_tr_chk,
        X_te_chk,
        y_bin_tr_chk,
        y_bin_te_chk,
        y_mc_tr_chk,
        y_mc_te_chk,
    ) = train_test_split(
        df[numeric_selected].to_numpy(dtype=np.float64),
        y_bin_arr,
        y_cat_str,
        test_size=0.20,
        random_state=42,
        stratify=y_label_str,
    )

    # Also test what happens if someone mistakenly stratifies on binary Is_Attack
    _, _, y_bin_tr_wrong, _, y_mc_tr_wrong, _ = train_test_split(
        df[numeric_selected].to_numpy(dtype=np.float64),
        y_bin_arr,
        y_cat_str,
        test_size=0.20,
        random_state=42,
        stratify=y_bin_arr,
    )

    train_x_aligned = np.allclose(X_train_unscaled[:, numeric_idx], X_tr_chk)
    test_x_aligned = np.allclose(X_test_unscaled[:, numeric_idx], X_te_chk)
    train_bin_aligned = np.array_equal(y_train_bin, y_bin_tr_chk)
    test_bin_aligned = np.array_equal(y_test_bin, y_bin_te_chk)
    train_mc_aligned = np.array_equal(y_train_mc, y_mc_tr_chk)
    test_mc_aligned = np.array_equal(y_test_mc, y_mc_te_chk)
    binary_strat_matches = np.array_equal(y_train_mc, y_mc_tr_wrong)

    print("\n" + "=" * 72)
    print("  TASK 2: STAGE 4 -> STAGE 8 SPLIT ALIGNMENT VERIFICATION")
    print("=" * 72)
    print(f"X_train_unscaled shape     : {X_train_unscaled.shape}")
    print(f"X_test_unscaled shape      : {X_test_unscaled.shape}")
    print(f"Total Train + Test rows    : {len(X_train_unscaled) + len(X_test_unscaled):,}")
    print(f"Saved y_train_multiclass   : {y_train_mc.shape} (exists on disk)")
    print(f"Saved y_test_multiclass    : {y_test_mc.shape} (exists on disk)")
    print(f"Feature row alignment      : train={train_x_aligned}, test={test_x_aligned}")
    print(f"Binary label alignment     : train={train_bin_aligned}, test={test_bin_aligned}")
    print(f"Multiclass label alignment : train={train_mc_aligned}, test={test_mc_aligned}")
    print(
        f"Binary-stratified rebuild  : matches={binary_strat_matches} "
        "(Stage 4 stratified on 15-class granular Label, NOT binary Is_Attack!)"
    )

    print("\nTrain vs Test 8-Category Breakdown (from aligned y_train_multiclass / y_test_multiclass):")
    tr_s = pd.Series(y_train_mc).value_counts()
    te_s = pd.Series(y_test_mc).value_counts()
    for cat in tr_s.index:
        tr_n = int(tr_s.get(cat, 0))
        te_n = int(te_s.get(cat, 0))
        print(f"  - {cat:<14} : train = {tr_n:>7,} | test = {te_n:>6,} | total = {tr_n + te_n:>7,}")

