"""
explain.py — Feature importance plots and SHAP explanations.
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import shap


def plot_feature_importances(rf_model, xgb_model, feature_names,
                             output_dir="reports/figures"):
    """Plot the top-10 feature importances for Random Forest and XGBoost."""
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    _save_importance(rf_model, feature_names, "Random Forest",
                     "Blues_r", "feature_importance_rf.png", output_dir)
    _save_importance(xgb_model, feature_names, "XGBoost",
                     "Oranges_r", "feature_importance_xgb.png", output_dir)


def generate_shap_explanation(model, X_test, feature_names,
                              output_dir="reports/figures"):
    """Generate and save a SHAP summary plot for a tree-based model."""
    os.makedirs(output_dir, exist_ok=True)
    print("Generating SHAP summary plot...")

    # Ensure DataFrame with correct column names
    if isinstance(X_test, pd.DataFrame):
        X_df = X_test.copy()
        X_df.columns = feature_names
    else:
        X_df = pd.DataFrame(X_test, columns=feature_names)

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_df)

    # Normalise output across SHAP versions
    if isinstance(sv, list):
        sv = sv[1]                          # binary classification list
    elif isinstance(sv, np.ndarray) and sv.ndim == 3:
        sv = sv[:, :, 1]                    # (samples, features, classes)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv, X_df, show=False)
    plt.title("SHAP Summary Plot (Test Set)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(output_dir, "shap_summary_plot.png")
    plt.savefig(path, dpi=100)
    plt.close()
    print(f"Saved SHAP plot → {path}")


# ---------------------------------------------------------------------------
# Private helper
# ---------------------------------------------------------------------------

def _save_importance(model, feature_names, label, palette, filename, output_dir):
    """Save a horizontal bar chart of the top-10 feature importances."""
    imp_df = (pd.DataFrame({"Feature": feature_names,
                            "Importance": model.feature_importances_})
              .sort_values("Importance", ascending=False)
              .head(10))

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=imp_df, x="Importance", y="Feature", hue="Feature",
                palette=palette, legend=False, ax=ax)
    ax.set_title(f"Top 10 Feature Importances — {label}",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"Saved {label} importance → {path}")
