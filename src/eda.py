"""
eda.py — Exploratory Data Analysis: generates and saves publication-ready EDA plots.
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def run_eda(df, output_dir="reports/figures"):
    """Generate EDA plots and save them to *output_dir*."""
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    print("Starting Exploratory Data Analysis...")

    _plot_class_distribution(df, output_dir)
    _plot_correlation_heatmap(df, output_dir)
    _plot_numerical_distributions(df, output_dir)
    _plot_categorical_attrition_rates(df, output_dir)

    print("EDA completed successfully.")


# ---------------------------------------------------------------------------
# Private helper functions
# ---------------------------------------------------------------------------

def _plot_class_distribution(df, output_dir):
    """Bar chart of Attrition class counts with percentage labels."""
    plt.figure(figsize=(6, 5))
    pcts = df["Attrition"].value_counts(normalize=True) * 100

    ax = sns.countplot(x="Attrition", hue="Attrition", data=df,
                       palette="Set2", legend=False)
    plt.title("Class Distribution of Attrition", fontsize=14, fontweight="bold")
    plt.xlabel("Attrition (Yes/No)", fontsize=12)
    plt.ylabel("Count", fontsize=12)

    for i, p in enumerate(ax.patches):
        h = p.get_height()
        ax.text(p.get_x() + p.get_width() / 2., h + 20,
                f"{int(h)}\n({pcts.iloc[i]:.1f}%)",
                ha="center", fontsize=11, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(output_dir, "class_distribution.png")
    plt.savefig(path, dpi=100)
    plt.close()
    print(f"  Saved → {path}")


def _plot_correlation_heatmap(df, output_dir):
    """Lower-triangle correlation heatmap of numerical features."""
    plt.figure(figsize=(12, 10))
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    sns.heatmap(corr, mask=mask, annot=False, cmap="coolwarm",
                fmt=".2f", linewidths=0.5)
    plt.title("Correlation Heatmap (Lower Triangle)",
              fontsize=16, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(output_dir, "correlation_heatmap.png")
    plt.savefig(path, dpi=100)
    plt.close()
    print(f"  Saved → {path}")


def _plot_numerical_distributions(df, output_dir):
    """Stacked histograms of key numerical features split by Attrition."""
    cols = ["Age", "MonthlyIncome", "YearsAtCompany", "DistanceFromHome"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for idx, col in enumerate(cols):
        ax = axes.ravel()[idx]
        sns.histplot(data=df, x=col, hue="Attrition",
                     multiple="stack", kde=True, ax=ax, palette="Set2")
        ax.set_title(f"Distribution of {col} by Attrition",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")

    plt.tight_layout()
    path = os.path.join(output_dir, "numerical_distributions.png")
    plt.savefig(path, dpi=100)
    plt.close()
    print(f"  Saved → {path}")


def _plot_categorical_attrition_rates(df, output_dir):
    """Horizontal bar charts of attrition rate (%) by categorical features."""
    cat_cols = ["OverTime", "JobRole", "MaritalStatus", "Department"]
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    tmp = df.copy()
    tmp["Attrition_Rate"] = tmp["Attrition"].map({"Yes": 1, "No": 0})

    for idx, col in enumerate(cat_cols):
        ax = axes.ravel()[idx]
        rate_df = tmp.groupby(col)["Attrition_Rate"].mean().reset_index()
        rate_df["Attrition_Rate"] = rate_df["Attrition_Rate"] * 100
        rates = rate_df.sort_values("Attrition_Rate", ascending=False)

        sns.barplot(data=rates, x="Attrition_Rate", y=col, hue=col,
                    ax=ax, palette="viridis", legend=False)
        ax.set_title(f"Attrition Rate by {col} (%)",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("Attrition Rate (%)")
        ax.set_ylabel(col)

        for p in ax.patches:
            w = p.get_width()
            ax.text(w + 0.5, p.get_y() + p.get_height() / 2.,
                    f"{w:.1f}%", va="center", fontsize=10, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(output_dir, "categorical_attrition_rates.png")
    plt.savefig(path, dpi=100)
    plt.close()
    print(f"  Saved → {path}")
