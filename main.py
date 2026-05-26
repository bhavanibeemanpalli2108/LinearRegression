import os
import sys
from typing import Optional

import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.data_cleaning import (
    coerce_low_cardinality_ints_to_categorical,
    drop_duplicate_rows,
    drop_target_leakage_columns,
    extract_datetime_features,
    handle_missing_values,
    missing_value_report,
    treat_outliers,
)
from src.eda import plot_correlation_heatmap, plot_boxplots, plot_feature_distributions
from src.preprocessing import prepare_feature_matrix
from src.train_model import train_linear_regression, train_test_split_data
from src.evaluate_model import calculate_regression_metrics
from src.utils import find_first_csv_in_raw, infer_target_column, load_dataset, save_cleaned_dataset


def main() -> None:
    raw_source = find_first_csv_in_raw()
    if raw_source:
        print(f"Loading dataset from raw folder: {raw_source}")
    else:
        print("No raw CSV found, falling back to sample dataset.")

    df = load_dataset()
    print("Loaded dataset with shape:", df.shape)
    print(df.head())

    raw_name = os.path.splitext(os.path.basename(raw_source))[0] if raw_source else "dataset"
    df = drop_duplicate_rows(df)
    print("After duplicate removal shape:", df.shape)

    report = missing_value_report(df)
    print("Missing values report:")
    print(report)

    df, summary = handle_missing_values(df)
    print("Missing value handling summary:")
    print(summary)

    df, datetime_features = extract_datetime_features(df)
    if datetime_features:
        print("Extracted datetime features:", datetime_features)

    target_col = infer_target_column(df)
    if target_col is None:
        raise ValueError("Unable to infer a regression target column from the dataset.")
    print(f"Using target column: {target_col}")

    df, converted_cols = coerce_low_cardinality_ints_to_categorical(
        df, exclude=[target_col]
    )
    if converted_cols:
        print("Converted low-cardinality integers to categorical:", converted_cols)

    df, leaked_cols = drop_target_leakage_columns(df, target_col)
    if leaked_cols:
        print("Dropped leakage columns:", leaked_cols)

    cleaned_path = save_cleaned_dataset(df, filename=f"cleaned_{raw_name}.csv")
    print(f"Cleaned dataset saved to: {cleaned_path}")

    df, outlier_info = treat_outliers(df)
    print("Outlier treatment summary:")
    print(outlier_info)

    X, y, dropped_features = prepare_feature_matrix(df, target_col=target_col)
    print("Dropped highly correlated features:", dropped_features)
    print("Feature matrix shape:", X.shape)

    X_train, X_test, y_train, y_test = train_test_split_data(X, y)
    model = train_linear_regression(X_train, y_train)
    metrics = calculate_regression_metrics(y_test, model.predict(X_test))

    print("Model evaluation metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")

    print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
