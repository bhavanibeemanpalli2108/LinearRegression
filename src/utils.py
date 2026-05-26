import glob
import os
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_DATA_DIR = os.path.join(ROOT_DIR, "data", "raw")
CLEANED_DATA_DIR = os.path.join(ROOT_DIR, "data", "cleaned")


def load_sample_dataset() -> pd.DataFrame:
    """Fallback sample dataset used only if no raw CSV is available."""
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame.copy()
    return df.sample(frac=1.0, random_state=42).reset_index(drop=True)


def find_first_csv_in_raw() -> Optional[str]:
    """Return the first CSV file path found in the raw data folder."""
    pattern = os.path.join(RAW_DATA_DIR, "*.csv")
    files = sorted(glob.glob(pattern))
    return files[0] if files else None


def load_dataset(csv_path: str = None) -> pd.DataFrame:
    """Load a CSV file if provided, else load the first raw dataset or sample data."""
    if csv_path and os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    raw_path = find_first_csv_in_raw()
    if raw_path:
        return pd.read_csv(raw_path)
    return load_sample_dataset()


def infer_target_column(df: pd.DataFrame) -> Optional[str]:
    """Infer the target column name from the dataset based on known naming patterns."""
    candidates = {"count", "target", "y", "rentals", "sales"}
    lower_to_original = {col.lower(): col for col in df.columns}
    for candidate in candidates:
        if candidate in lower_to_original:
            return lower_to_original[candidate]
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    return numeric_cols[-1] if numeric_cols else None


def save_dataset(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False)


def save_cleaned_dataset(df: pd.DataFrame, filename: str = "cleaned_dataset.csv") -> str:
    """Save cleaned dataset to the cleaned data folder and return the file path."""
    os.makedirs(CLEANED_DATA_DIR, exist_ok=True)
    path = os.path.join(CLEANED_DATA_DIR, filename)
    df.to_csv(path, index=False)
    return path
