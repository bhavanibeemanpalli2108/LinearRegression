import os
import sys

import streamlit as st
import pandas as pd

# Ensure project root is on sys.path so `src` imports resolve correctly.
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.data_cleaning import (
    drop_duplicate_rows,
    handle_missing_values,
    missing_value_report,
    treat_outliers,
)
from src.eda import (
    plot_boxplots,
    plot_correlation_heatmap,
    plot_feature_distributions,
    plot_missing_values,
    summary_statistics,
)
from src.evaluate_model import calculate_regression_metrics, plot_actual_vs_predicted, plot_residuals
from src.preprocessing import prepare_feature_matrix
from src.train_model import train_linear_regression, train_test_split_data
from src.utils import find_first_csv_in_raw, infer_target_column, load_dataset


@st.cache_data
def load_data(uploaded_file):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    return load_dataset()


st.set_page_config(page_title="Linear Regression Explorer", layout="wide")
st.title("Linear Regression Data Science Pipeline")
st.write(
    "Explore data cleaning, EDA, outlier handling, feature selection, and regression model performance in one interactive app."
)

with st.sidebar:
    st.header("Configuration")
    uploaded_file = st.file_uploader("Upload your CSV dataset", type=["csv"])
    correlation_threshold = st.slider(
        "Correlation threshold", min_value=0.70, max_value=0.99, value=0.90, step=0.01
    )
    outlier_method = st.selectbox(
        "Outlier treatment",
        ["clip", "remove"],
        index=0,
        help="Clip extreme values to IQR bounds or remove outlier rows.",
    )
    numeric_strategy = st.selectbox("Numeric missing strategy", ["median", "mean"], index=0)
    categorical_strategy = st.selectbox(
        "Categorical missing strategy", ["most_frequent", "constant"], index=0
    )
    test_size = st.slider("Test set size", min_value=10, max_value=40, value=20, step=5)
    show_raw = st.checkbox("Show raw data", value=False)


df = load_data(uploaded_file)
raw_source = find_first_csv_in_raw()
if uploaded_file is None and raw_source is not None:
    st.sidebar.markdown(f"**Loaded raw dataset:** `{raw_source}`")

if df is None or df.empty:
    st.warning("Upload a CSV or use the built-in sample dataset to continue.")
else:
    st.subheader("Dataset Overview")
    st.write(f"Rows: {len(df)}, Columns: {len(df.columns)}")
    if show_raw:
        st.dataframe(df.head(10))

    st.subheader("Data Types and Summary")
    st.dataframe(df.dtypes.apply(lambda x: x.name).to_frame("dtype"))

    st.subheader("Missing Value Summary")
    missing_report = missing_value_report(df)
    st.dataframe(missing_report)
    if missing_report[missing_report["missing_count"] > 0].shape[0] > 0:
        st.pyplot(plot_missing_values(df))

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    if numeric_cols:
        st.subheader("Correlation Heatmap")
        st.pyplot(plot_correlation_heatmap(df, cols=numeric_cols))

    if numeric_cols:
        st.subheader("Numeric Feature Distributions")
        st.pyplot(plot_feature_distributions(df, cols=numeric_cols[:9]))
        st.subheader("Outlier Boxplots")
        st.pyplot(plot_boxplots(df, cols=numeric_cols[:9]))

    default_target = infer_target_column(df)
    if default_target not in numeric_cols:
        default_target = numeric_cols[-1] if numeric_cols else None

    target_column = st.selectbox(
        "Target variable",
        options=numeric_cols,
        index=numeric_cols.index(default_target) if default_target in numeric_cols else 0,
    ) if numeric_cols else None

    if target_column is not None:
        st.subheader("Data Cleaning")
        cleaned_df = drop_duplicate_rows(df)
        cleaned_df, missing_summary = handle_missing_values(
            cleaned_df,
            numeric_strategy=numeric_strategy,
            categorical_strategy=categorical_strategy,
        )
        cleaned_df, outlier_info = treat_outliers(
            cleaned_df, method=outlier_method, factor=1.5
        )

        st.write("Duplicate rows removed and missing values handled.")
        st.write(missing_summary)
        st.write(outlier_info)

        st.subheader("Preprocessing and Feature Reduction")
        X, y, dropped_features = prepare_feature_matrix(
            cleaned_df, target_col=target_column, correlation_threshold=correlation_threshold
        )
        st.write(f"Dropped highly correlated features: {dropped_features}")
        st.write(f"Feature matrix shape after encoding and scaling: {X.shape}")

        st.subheader("Model Training and Evaluation")
        X_train, X_test, y_train, y_test = train_test_split_data(
            X, y, test_size=test_size / 100.0
        )
        model = train_linear_regression(X_train, y_train)
        predictions = model.predict(X_test)
        metrics = calculate_regression_metrics(y_test, predictions)

        st.metric("R² score", f"{metrics['r2_score']:.4f}")
        st.metric("RMSE", f"{metrics['root_mean_squared_error']:.4f}")
        st.metric("MAE", f"{metrics['mean_absolute_error']:.4f}")

        st.subheader("Prediction Diagnostics")
        st.pyplot(plot_actual_vs_predicted(y_test, predictions))
        st.pyplot(plot_residuals(y_test, predictions))

        if hasattr(model, "coef_"):
            st.subheader("Model Coefficients")
            coefs = pd.DataFrame(
                {"feature": X.columns, "coefficient": model.coef_}
            ).sort_values(by="coefficient", key=abs, ascending=False)
            st.dataframe(coefs.head(10))
