from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def remove_highly_correlated_features(
    df: pd.DataFrame,
    threshold: float = 0.9,
    exclude: List[str] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Drop highly correlated numeric features based on a correlation threshold."""
    exclude = exclude or []
    numeric_df = df.select_dtypes(include=[np.number]).copy()
    numeric_df = numeric_df.drop(columns=[c for c in exclude if c in numeric_df.columns], errors="ignore")
    corr_matrix = numeric_df.corr().abs()
    upper_triangle = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper_triangle.columns if any(upper_triangle[col] > threshold)]
    return df.drop(columns=to_drop, errors="ignore"), to_drop


def encode_categorical(
    df: pd.DataFrame,
    categorical_cols: List[str] = None,
) -> pd.DataFrame:
    """Encode categorical variables using one-hot encoding."""
    categorical_cols = categorical_cols or df.select_dtypes(include=["object", "category"]).columns.tolist()
    if not categorical_cols:
        return df.copy()
    return pd.get_dummies(df, columns=categorical_cols, drop_first=True)


def scale_numerical_features(
    df: pd.DataFrame,
    numerical_cols: List[str] = None,
) -> pd.DataFrame:
    """Scale numeric features with standard scaling."""
    df_scaled = df.copy()
    numerical_cols = numerical_cols or df_scaled.select_dtypes(include=[np.number]).columns.tolist()
    if numerical_cols:
        scaler = StandardScaler()
        df_scaled[numerical_cols] = scaler.fit_transform(df_scaled[numerical_cols])
    return df_scaled


def split_features_target(df: pd.DataFrame, target_col: str):
    """Split the dataset into X features and y target."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in the dataset.")
    X = df.drop(columns=[target_col])
    y = df[target_col].copy()
    return X, y


def prepare_feature_matrix(
    df: pd.DataFrame,
    target_col: str,
    correlation_threshold: float = 0.9,
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """Prepare feature matrix by removing correlated features, encoding categories, and scaling numerics."""
    df_reduced, dropped_features = remove_highly_correlated_features(
        df, threshold=correlation_threshold, exclude=[target_col]
    )
    X, y = split_features_target(df_reduced, target_col)
    X_encoded = encode_categorical(X)
    X_scaled = scale_numerical_features(X_encoded)
    return X_scaled, y, dropped_features
