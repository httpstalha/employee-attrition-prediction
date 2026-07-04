"""
verify.py — End-to-end pipeline runner and verification script.

Usage:
    python src/verify.py
"""

import os
import sys

# Ensure src/ is importable when invoked directly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import load_and_clean
from eda import run_eda
from preprocessing import preprocess_data
from models import train_baseline_models, tune_random_forest, save_model
from evaluate import evaluate_models
from explain import plot_feature_importances, generate_shap_explanation
from generate_report import create_pdf_report, generate_markdown_report


# ── Paths ─────────────────────────────────────────────────────────────────
RAW_CSV       = "data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv"
PROCESSED_PKL = "data/processed/train_test_split.pkl"
MODEL_PKL     = "models/best_model.pkl"
FIGURES_DIR   = "reports/figures"
PDF_REPORT    = "reports/Employee_Attrition_Report.pdf"
MD_REPORT     = "reports/Employee_Attrition_Report.md"

EDA_PLOTS = [
    "class_distribution.png",
    "correlation_heatmap.png",
    "numerical_distributions.png",
    "categorical_attrition_rates.png",
]


def run_pipeline():
    """Execute and verify every stage of the ML pipeline."""
    _banner("Starting End-to-End ML Pipeline")

    # 1 ── Data Loading & Cleaning ─────────────────────────────────────────
    df = load_and_clean(RAW_CSV)
    assert df.shape == (1470, 31), f"Unexpected shape: {df.shape}"
    _ok("Step 1: Data Loading & Cleaning")

    # 2 ── Exploratory Data Analysis ───────────────────────────────────────
    run_eda(df, FIGURES_DIR)
    for plot in EDA_PLOTS:
        assert os.path.exists(os.path.join(FIGURES_DIR, plot)), f"Missing: {plot}"
    _ok("Step 2: EDA Plots Generated")

    # 3 ── Preprocessing ───────────────────────────────────────────────────
    X_train, X_test, y_train, y_test, feature_names = preprocess_data(df)
    assert X_test.shape[0] == 294, f"Test size mismatch: {len(X_test)}"
    assert os.path.exists(PROCESSED_PKL), "Processed cache missing"
    _ok("Step 3: Preprocessing Pipeline")

    # 4 ── Model Training & Tuning ─────────────────────────────────────────
    models = train_baseline_models(X_train, y_train)
    for name in ("LogisticRegression", "DecisionTreeClassifier",
                 "RandomForestClassifier", "XGBClassifier"):
        assert name in models, f"{name} missing"

    best_rf = tune_random_forest(X_train, y_train)
    models["TunedRandomForest"] = best_rf

    save_model(best_rf, MODEL_PKL)
    assert os.path.exists(MODEL_PKL), "Model save failed"
    _ok("Step 4: Model Training & Tuning")

    # 5 ── Evaluation ──────────────────────────────────────────────────────
    metrics_df = evaluate_models(models, X_test, y_test, FIGURES_DIR)
    assert os.path.exists(f"{FIGURES_DIR}/model_comparison_chart.png")
    assert os.path.exists(f"{FIGURES_DIR}/roc_curves_comparison.png")
    for name in models:
        assert os.path.exists(f"{FIGURES_DIR}/confusion_matrix_{name}.png")
    _ok("Step 5: Model Evaluation")

    # 6 ── Explainability ──────────────────────────────────────────────────
    plot_feature_importances(models["RandomForestClassifier"],
                             models["XGBClassifier"],
                             feature_names, FIGURES_DIR)
    generate_shap_explanation(best_rf, X_test, feature_names, FIGURES_DIR)
    assert os.path.exists(f"{FIGURES_DIR}/feature_importance_rf.png")
    assert os.path.exists(f"{FIGURES_DIR}/feature_importance_xgb.png")
    assert os.path.exists(f"{FIGURES_DIR}/shap_summary_plot.png")
    _ok("Step 6: Feature Importance & SHAP")

    # 7 ── Report Generation ───────────────────────────────────────────────
    create_pdf_report(metrics_df, PDF_REPORT)
    generate_markdown_report(metrics_df, MD_REPORT)
    assert os.path.exists(PDF_REPORT), "PDF report missing"
    assert os.path.exists(MD_REPORT), "Markdown report missing"
    _ok("Step 7: Reports Generated")

    _banner("All Steps Passed ✓")


# ── Helpers ───────────────────────────────────────────────────────────────

def _banner(msg):
    print(f"\n{'=' * 54}\n  {msg}\n{'=' * 54}")

def _ok(step):
    print(f"✓ {step}")


if __name__ == "__main__":
    run_pipeline()
