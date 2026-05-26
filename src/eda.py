import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive statistics for the dataset."""
    return df.describe(include="all").transpose()


def plot_missing_values(df: pd.DataFrame, figsize=(10, 5)):
    """Return a figure showing missing value counts for each column."""
    missing = df.isna().sum()
    fig, ax = plt.subplots(figsize=figsize)
    missing[missing > 0].sort_values(ascending=False).plot.bar(ax=ax, color="#5a7fb1")
    ax.set_title("Missing Values by Column")
    ax.set_ylabel("Missing Count")
    ax.set_xlabel("")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, cols=None, figsize=(12, 10)):
    """Return a correlation heatmap for numeric features."""
    if cols is None:
        cols = df.select_dtypes(include=["number"]).columns.tolist()
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", ax=ax, square=True)
    ax.set_title("Correlation Heatmap")
    fig.tight_layout()
    return fig


def plot_boxplots(df: pd.DataFrame, cols=None, figsize=(14, 8)):
    """Return a grid of boxplots for numeric columns."""
    if cols is None:
        cols = df.select_dtypes(include=["number"]).columns.tolist()
    cols = list(cols)
    if not cols:
        raise ValueError("No numeric columns available for boxplots.")
    rows = (len(cols) + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=figsize)
    axes = axes.flatten()
    for idx, col in enumerate(cols):
        sns.boxplot(y=df[col], ax=axes[idx], color="#7aa1f0")
        axes[idx].set_title(col)
    for idx in range(len(cols), len(axes)):
        axes[idx].axis("off")
    fig.tight_layout()
    return fig


def plot_feature_distributions(df: pd.DataFrame, cols=None, figsize=(14, 10)):
    """Return a set of histograms for numeric features."""
    if cols is None:
        cols = df.select_dtypes(include=["number"]).columns.tolist()
    cols = list(cols)
    rows = (len(cols) + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=figsize)
    axes = axes.flatten()
    for idx, col in enumerate(cols):
        sns.histplot(df[col], kde=True, ax=axes[idx], color="#66c2a5")
        axes[idx].set_title(col)
    for idx in range(len(cols), len(axes)):
        axes[idx].axis("off")
    fig.tight_layout()
    return fig
