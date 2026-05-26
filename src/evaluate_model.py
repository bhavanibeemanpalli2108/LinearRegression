import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_regression_metrics(y_true, y_pred):
    """Return core regression metrics for model evaluation."""
    y_true_arr = np.array(y_true).reshape(-1)
    y_pred_arr = np.array(y_pred).reshape(-1)
    mse = mean_squared_error(y_true_arr, y_pred_arr)
    return {
        "mean_squared_error": mse,
        "root_mean_squared_error": np.sqrt(mse),
        "mean_absolute_error": mean_absolute_error(y_true_arr, y_pred_arr),
        "r2_score": r2_score(y_true_arr, y_pred_arr),
    }


def plot_actual_vs_predicted(y_true, y_pred, figsize=(8, 6)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(y_true, y_pred, alpha=0.6, color="#4c78a8")
    ax.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], "r--", lw=2)
    ax.set_title("Actual vs Predicted")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_residuals(y_true, y_pred, figsize=(8, 6)):
    residuals = np.array(y_true) - np.array(y_pred)
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(y_pred, residuals, alpha=0.6, color="#2ca02c")
    ax.axhline(0, linestyle="--", color="red", linewidth=1)
    ax.set_title("Residuals vs Predicted")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Residual")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig
