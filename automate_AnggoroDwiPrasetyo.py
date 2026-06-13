"""
automate_AnggoroDwiPrasetyo.py
=====================
Script otomatisasi preprocessing dataset Heart Disease UCI.
Dibuat untuk memenuhi Kriteria 1 (Skilled/Advanced) submission MSML Dicoding.

Penggunaan:
    python automate_AnggoroDwiPrasetyo.py --input heart.csv --output heart_preprocessing/

Atau tanpa argumen (menggunakan default path):
    python automate_AnggoroDwiPrasetyo.py
"""

import os
import argparse
import logging
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# ─── Setup Logging ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# ─── Konstanta ────────────────────────────────────────────────────────────────
NUMERICAL_COLS = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
CATEGORICAL_COLS = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
TARGET_COL = 'target'
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_data(filepath: str) -> pd.DataFrame:
    """Memuat dataset dari file CSV."""
    logger.info(f"Memuat dataset dari: {filepath}")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File tidak ditemukan: {filepath}")
    df = pd.read_csv(filepath)
    logger.info(f"Dataset berhasil dimuat → shape: {df.shape}")
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Menghapus data duplikat."""
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df)
    logger.info(f"Duplikat dihapus: {removed} baris (dari {before} → {len(df)})")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Menangani missing values dengan imputasi."""
    total_missing = df.isnull().sum().sum()
    logger.info(f"Total missing values ditemukan: {total_missing}")

    # Imputasi numerik dengan median
    num_imputer = SimpleImputer(strategy='median')
    existing_num = [c for c in NUMERICAL_COLS if c in df.columns]
    if existing_num:
        df[existing_num] = num_imputer.fit_transform(df[existing_num])

    # Imputasi kategorik dengan modus
    cat_imputer = SimpleImputer(strategy='most_frequent')
    existing_cat = [c for c in CATEGORICAL_COLS if c in df.columns]
    if existing_cat:
        df[existing_cat] = cat_imputer.fit_transform(df[existing_cat])

    logger.info("Missing values berhasil ditangani dengan imputasi")
    return df


def remove_outliers_iqr(df: pd.DataFrame, columns: list, factor: float = 1.5) -> pd.DataFrame:
    """Menghapus outlier menggunakan metode IQR."""
    before = len(df)
    for col in columns:
        if col not in df.columns:
            continue
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - factor * IQR
        upper = Q3 + factor * IQR
        df = df[(df[col] >= lower) & (df[col] <= upper)]

    df = df.reset_index(drop=True)
    removed = before - len(df)
    logger.info(f"Outlier dihapus: {removed} baris (dari {before} → {len(df)})")
    return df


def split_data(df: pd.DataFrame):
    """Memisahkan fitur dan target, lalu split train-test."""
    X = df.drop(TARGET_COL, axis=1)
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    logger.info(
        f"Split selesai → Train: {X_train.shape}, Test: {X_test.shape}"
    )
    return X_train, X_test, y_train, y_test


def normalize_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Normalisasi fitur numerik dengan StandardScaler."""
    scaler = StandardScaler()
    existing_num = [c for c in NUMERICAL_COLS if c in X_train.columns]

    X_train = X_train.copy()
    X_test = X_test.copy()

    X_train[existing_num] = scaler.fit_transform(X_train[existing_num])
    X_test[existing_num] = scaler.transform(X_test[existing_num])

    logger.info(f"Normalisasi StandardScaler diterapkan pada: {existing_num}")
    return X_train, X_test, scaler


def save_outputs(
    X_train, X_test, y_train, y_test, df_clean, output_dir: str
) -> None:
    """Menyimpan semua output ke folder tujuan."""
    os.makedirs(output_dir, exist_ok=True)

    train_data = X_train.copy()
    train_data[TARGET_COL] = y_train.values
    test_data = X_test.copy()
    test_data[TARGET_COL] = y_test.values

    train_path = os.path.join(output_dir, 'heart_train.csv')
    test_path = os.path.join(output_dir, 'heart_test.csv')
    clean_path = os.path.join(output_dir, 'heart_clean.csv')

    train_data.to_csv(train_path, index=False)
    test_data.to_csv(test_path, index=False)
    df_clean.to_csv(clean_path, index=False)

    logger.info(f"Output disimpan:")
    logger.info(f"  ✅ {train_path}  ({len(train_data)} baris)")
    logger.info(f"  ✅ {test_path}   ({len(test_data)} baris)")
    logger.info(f"  ✅ {clean_path}  ({len(df_clean)} baris)")


def preprocess(input_path: str, output_dir: str) -> dict:
    """
    Pipeline preprocessing end-to-end.

    Returns:
        dict berisi X_train, X_test, y_train, y_test yang sudah siap latih.
    """
    logger.info("=" * 60)
    logger.info("  MULAI PIPELINE PREPROCESSING — Heart Disease Dataset")
    logger.info("=" * 60)

    # Langkah 1: Load
    df = load_data(input_path)

    # Langkah 2: Hapus duplikat
    df = remove_duplicates(df)

    # Langkah 3: Tangani missing values
    df = handle_missing_values(df)

    # Langkah 4: Hapus outlier
    df = remove_outliers_iqr(df, NUMERICAL_COLS)

    # Simpan versi clean sebelum split
    df_clean = df.copy()

    # Langkah 5: Split train-test
    X_train, X_test, y_train, y_test = split_data(df)

    # Langkah 6: Normalisasi
    X_train, X_test, scaler = normalize_features(X_train, X_test)

    # Langkah 7: Simpan output
    save_outputs(X_train, X_test, y_train, y_test, df_clean, output_dir)

    logger.info("=" * 60)
    logger.info("  PREPROCESSING SELESAI — Data siap untuk pelatihan model")
    logger.info("=" * 60)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
    }


# ─── Entry Point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automate Heart Disease Preprocessing")
    parser.add_argument(
        "--input", type=str, default="heart.csv",
        help="Path ke file CSV raw (default: heart.csv)"
    )
    parser.add_argument(
        "--output", type=str, default="heart_preprocessing",
        help="Folder output untuk menyimpan hasil preprocessing (default: heart_preprocessing/)"
    )
    args = parser.parse_args()

    result = preprocess(args.input, args.output)
    print("\n✅ Preprocessing berhasil! Data siap dilatih.")
    print(f"   X_train shape : {result['X_train'].shape}")
    print(f"   X_test shape  : {result['X_test'].shape}")
