"""
evaluate.py — Model evaluation, metrics comparison, confusion matrices, and ROC curves.
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc,
)


def evaluate_models(models, X_test, y_test, output_dir="reports/figures"):
    """
    Evaluate all models on the test set and generate:
      - Per-model confusion matrix PNG
      - Combined ROC curve PNG
      - Grouped bar chart comparison PNG

    Returns a DataFrame of metrics sorted by F1-score.
    """
    os.makedirs(output_dir, exist_ok=True)
    metrics_rows = []

    # Dedicated figure for ROC curves
    fig_roc, ax_roc = plt.subplots(figsize=(10, 8))

    for name, model in models.items():
        y_pred = model.predict(X_test)

        # Metrics
        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        f1   = f1_score(y_test, y_pred, zero_division=0)
        metrics_rows.append({
            "Model": name, "Accuracy": acc,
            "Precision": prec, "Recall": rec, "F1-score": f1,
        })

        # Confusion matrix
        _save_confusion_matrix(y_test, y_pred, name, output_dir)

        # ROC curve (if model supports probabilities)
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            ax_roc.plot(fpr, tpr, label=f"{name} (AUC = {auc(fpr, tpr):.2f})")

    # Finalize ROC figure
    ax_roc.plot([0, 1], [0, 1], "k--", label="Random Guess (AUC = 0.50)")
    ax_roc.set(xlim=[0, 1], ylim=[0, 1.05],
               xlabel="False Positive Rate", ylabel="True Positive Rate",
               title="ROC Curves Comparison")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(True, linestyle="--", alpha=0.7)
    fig_roc.tight_layout()
    fig_roc.savefig(os.path.join(output_dir, "roc_curves_comparison.png"), dpi=100)
    plt.close(fig_roc)

    # Metrics table
    metrics_df = (pd.DataFrame(metrics_rows)
                  .sort_values("F1-score", ascending=False)
                  .reset_index(drop=True))

    print("\n--- Model Evaluation Summary (Sorted by F1-score) ---")
    print(metrics_df.to_string(index=False))

    # Grouped bar chart
    _save_comparison_chart(metrics_df, output_dir)

    return metrics_df


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _save_confusion_matrix(y_true, y_pred, model_name, output_dir):
    """Save a confusion-matrix heatmap for a single model."""
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Attrition", "Attrition"],
                yticklabels=["No Attrition", "Attrition"], ax=ax)
    ax.set_title(f"Confusion Matrix: {model_name}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"confusion_matrix_{model_name}.png"), dpi=100)
    plt.close(fig)


def _save_comparison_chart(metrics_df, output_dir):
    """Save a grouped bar chart comparing model metrics."""
    melted = pd.melt(metrics_df, id_vars="Model",
                     var_name="Metric", value_name="Value")

    fig, ax = plt.subplots(figsize=(12, 7))
    sns.barplot(data=melted, x="Model", y="Value", hue="Metric",
                palette="Set1", ax=ax)
    ax.set_title("Model Metrics Comparison", fontsize=15, fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.7)

    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.text(p.get_x() + p.get_width() / 2., h + 0.01,
                    f"{h:.2f}", ha="center", fontsize=9, fontweight="bold")

    fig.tight_layout()
    path = os.path.join(output_dir, "model_comparison_chart.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"Saved comparison chart → {path}")
