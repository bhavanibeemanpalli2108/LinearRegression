from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer


def drop_duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows from the dataset."""
    return df.drop_duplicates().reset_index(drop=True)


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return a report of missing values by column."""
    missing = df.isna().sum()
    percent = 100 * missing / len(df)
    return pd.DataFrame(
        {
            "missing_count": missing,
            "missing_percent": percent,
        }
    ).sort_values("missing_count", ascending=False)


def coerce_low_cardinality_ints_to_categorical(
    df: pd.DataFrame,
    max_unique: int = 10,
    exclude: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Convert low-cardinality integer columns to categorical type."""
    exclude = exclude or []
    df_clean = df.copy()
    converted = []
    for col in df_clean.select_dtypes(include=["int64", "int32"]).columns:
        if col in exclude:
            continue
        if df_clean[col].nunique(dropna=False) <= max_unique:
            df_clean[col] = df_clean[col].astype("category")
            converted.append(col)
    return df_clean, converted


def extract_datetime_features(
    df: pd.DataFrame,
    datetime_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Parse datetime columns and extract date/time features."""
    df_clean = df.copy()
    if datetime_cols is None:
        datetime_cols = [
            col for col in df_clean.columns if "date" in col.lower() or "time" in col.lower()
        ]

    created_features = []
    for col in datetime_cols:
        if col not in df_clean.columns:
            continue
        dt = pd.to_datetime(df_clean[col], errors="coerce")
        if dt.isna().all():
            continue
        df_clean[f"{col}_year"] = dt.dt.year
        df_clean[f"{col}_month"] = dt.dt.month
        df_clean[f"{col}_day"] = dt.dt.day
        df_clean[f"{col}_hour"] = dt.dt.hour
        df_clean[f"{col}_weekday"] = dt.dt.weekday
        df_clean = df_clean.drop(columns=[col])
        created_features.extend(
            [
                f"{col}_year",
                f"{col}_month",
                f"{col}_day",
                f"{col}_hour",
                f"{col}_weekday",
            ]
        )
    return df_clean, created_features


def drop_target_leakage_columns(
    df: pd.DataFrame,
    target_col: str,
    leakage_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Drop known leakage columns when predicting a target column."""
    df_clean = df.copy()
    if leakage_cols is None:
        leakage_cols = []
        if target_col == "count":
            leakage_cols = ["casual", "registered"]

    dropped = [col for col in leakage_cols if col in df_clean.columns]
    return df_clean.drop(columns=dropped, errors="ignore"), dropped


def handle_missing_values(
    df: pd.DataFrame,
    numeric_strategy: str = "median",
    categorical_strategy: str = "most_frequent",
    fill_const: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Impute missing values efficiently for numerical and categorical columns."""
    df_clean = df.copy()
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df_clean.select_dtypes(include=["object", "category"]).columns.tolist()

    if fill_const is not None:
        df_clean = df_clean.fillna(fill_const)
    else:
        if numeric_cols:
            num_imputer = SimpleImputer(strategy=numeric_strategy)
            df_clean[numeric_cols] = num_imputer.fit_transform(df_clean[numeric_cols])
        if categorical_cols:
            cat_imputer = SimpleImputer(strategy=categorical_strategy, fill_value="missing")
            df_clean[categorical_cols] = cat_imputer.fit_transform(df_clean[categorical_cols])

    return (
        df_clean,
        {
            "numeric_columns": len(numeric_cols),
            "categorical_columns": len(categorical_cols),
            "missing_after": int(df_clean.isna().sum().sum()),
        },
    )


def calculate_iqr_bounds(series: pd.Series, factor: float = 1.5) -> Tuple[float, float]:
    series_clean = series.dropna()
    q1 = series_clean.quantile(0.25)
    q3 = series_clean.quantile(0.75)
    iqr = q3 - q1
    return q1 - factor * iqr, q3 + factor * iqr


def detect_outliers(
    df: pd.DataFrame,
    cols: Optional[List[str]] = None,
    factor: float = 1.5,
) -> Dict[str, int]:
    """Return the number of outliers for each selected numeric column."""
    numeric_cols = cols or df.select_dtypes(include=[np.number]).columns.tolist()
    outliers = {}
    for col in numeric_cols:
        lower, upper = calculate_iqr_bounds(df[col], factor=factor)
        mask = (df[col] < lower) | (df[col] > upper)
        outliers[col] = int(mask.sum())
    return outliers


def treat_outliers(
    df: pd.DataFrame,
    cols: Optional[List[str]] = None,
    factor: float = 1.5,
    method: str = "clip",
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Treat outliers by clipping or removing them from numerical columns."""
    df_clean = df.copy()
    numeric_cols = cols or df_clean.select_dtypes(include=[np.number]).columns.tolist()
    outlier_summary = {}
    drop_mask = pd.Series(False, index=df_clean.index)

    for col in numeric_cols:
        lower, upper = calculate_iqr_bounds(df_clean[col], factor=factor)
        mask = (df_clean[col] < lower) | (df_clean[col] > upper)
        outlier_summary[col] = int(mask.sum())
        if method == "clip":
            df_clean[col] = df_clean[col].clip(lower, upper)
        elif method == "remove":
            drop_mask = drop_mask | mask

    if method == "remove":
        df_clean = df_clean.loc[~drop_mask].reset_index(drop=True)

    return df_clean, {
        "method": method,
        "outlier_counts": outlier_summary,
        "rows_after": len(df_clean),
    }
