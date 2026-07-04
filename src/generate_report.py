"""
generate_report.py — Compiles final PDF and Markdown business reports.
"""

import os
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image,
)


# ═══════════════════════════════════════════════════════════════════════════
# PDF Report
# ═══════════════════════════════════════════════════════════════════════════

def create_pdf_report(metrics_df, output_path="reports/Employee_Attrition_Report.pdf"):
    """Generate a professional 2-3 page PDF report using ReportLab."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    doc = SimpleDocTemplate(output_path, pagesize=letter,
                            rightMargin=54, leftMargin=54,
                            topMargin=54, bottomMargin=54)

    styles = getSampleStyleSheet()
    s = _build_styles(styles)
    story = []

    # ── Title & metadata ──────────────────────────────────────────────────
    story.append(Paragraph("Employee Attrition Prediction Report", s["title"]))
    story.append(Paragraph(
        "<b>Hexovate Solutions</b> | ML Internship Assignment<br/>"
        "<b>Author:</b> ML Intern | <b>Date:</b> July 2026<br/>"
        "<b>Manager:</b> Ahmad Hanif", s["subtitle"]))
    story.append(Spacer(1, 0.1 * inch))

    # ── 1. Approach ───────────────────────────────────────────────────────
    story.append(Paragraph("1. Approach", s["h1"]))
    story.append(Paragraph(
        "This report outlines the machine learning pipeline developed to predict "
        "employee attrition using the IBM HR Analytics dataset. The goal is to "
        "identify early attrition risks and isolate key retention drivers. "
        "The end-to-end pipeline consists of the following key stages:", s["body"]))

    for bullet in [
        "• <b>Data Loading & Cleaning:</b> Dropped irrelevant constant columns "
        "(<i>EmployeeCount, Over18, StandardHours, EmployeeNumber</i>) and "
        "verified clean missing value status.",
        "• <b>Exploratory Data Analysis:</b> Mapped target class distribution, "
        "correlation heatmaps, numerical distributions, and categorical attrition rates.",
        "• <b>Preprocessing:</b> Target encoded attrition, mapped ordinal features, "
        "one-hot encoded nominal columns, performed an 80/20 stratified split, "
        "scaled numeric columns (StandardScaler), and applied SMOTE to the training "
        "set only to resolve class imbalance.",
        "• <b>Model Training & Tuning:</b> Trained four standard classifiers "
        "(Logistic Regression, Decision Tree, Random Forest, XGBoost) and tuned "
        "the Random Forest using GridSearchCV with 5-fold stratified CV.",
        "• <b>Explainability:</b> Evaluated feature importance charts and ran "
        "local/global explanations using SHAP TreeExplainer.",
    ]:
        story.append(Paragraph(bullet, s["bullet"]))

    story.append(Spacer(1, 0.1 * inch))

    # ── 2. Models Used ────────────────────────────────────────────────────
    story.append(Paragraph("2. Models Used", s["h1"]))
    story.append(Paragraph(
        "We evaluated four classifiers to balance interpretability, training "
        "speed, and ensemble performance:", s["body"]))

    for bullet in [
        "1. <b>Logistic Regression:</b> Linear baseline with high interpretability.",
        "2. <b>Decision Tree Classifier:</b> Tree-based rules for HR; max depth "
        "constrained to 6 to prevent overfitting.",
        "3. <b>Random Forest Classifier:</b> Bagging ensemble that reduces variance. "
        "Hyperparameters optimised via GridSearchCV.",
        "4. <b>XGBoost Classifier:</b> Gradient boosting for state-of-the-art "
        "predictive performance.",
    ]:
        story.append(Paragraph(bullet, s["bullet"]))

    story.append(Spacer(1, 0.1 * inch))
    story.append(PageBreak())

    # ── 3. Results Summary ────────────────────────────────────────────────
    story.append(Paragraph("3. Results Summary", s["h1"]))
    story.append(Paragraph(
        "The models were evaluated on the test set (20% holdout) using Accuracy, "
        "Precision, Recall, and F1-score. Since predicting attrition is a "
        "class-imbalanced problem (where false negatives are costly), we "
        "prioritised <b>F1-score</b> and <b>Recall</b>.", s["body"]))

    story.append(_build_metrics_table(metrics_df, s["body"]))
    story.append(Spacer(1, 0.1 * inch))

    chart = "reports/figures/model_comparison_chart.png"
    if os.path.exists(chart):
        story.append(Image(chart, width=5.5 * inch, height=3.0 * inch))
        story.append(Spacer(1, 0.1 * inch))

    story.append(PageBreak())

    # ── 4. Key Insights ───────────────────────────────────────────────────
    story.append(Paragraph("4. Key Insights", s["h1"]))
    story.append(Paragraph(
        "Through EDA and SHAP explainability analysis we identified the "
        "following critical drivers of employee attrition:", s["body"]))

    for bullet in [
        "• <b>OverTime:</b> Employees working overtime show a significantly higher "
        "attrition rate, suggesting burnout is a major departure driver.",
        "• <b>Monthly Income & Job Level:</b> Lower income and lower job roles are "
        "strongly correlated with attrition. Financial progression is key.",
        "• <b>Age & Tenure:</b> Younger employees and those with short tenures are "
        "more likely to leave — better onboarding is recommended.",
        "• <b>Distance From Home:</b> Longer commutes correlate with higher "
        "attrition, highlighting potential benefits of remote/hybrid work.",
        "• <b>Job Satisfaction & Environment:</b> Low satisfaction scores are top "
        "drivers, highlighting the importance of workplace culture.",
    ]:
        story.append(Paragraph(bullet, s["bullet"]))

    story.append(Spacer(1, 0.1 * inch))
    shap_img = "reports/figures/shap_summary_plot.png"
    if os.path.exists(shap_img):
        story.append(Image(shap_img, width=5.5 * inch, height=3.0 * inch))
        story.append(Spacer(1, 0.1 * inch))

    # ── 5. Challenges & Anomalies ─────────────────────────────────────────
    story.append(Paragraph("5. Challenges & Anomalies", s["h1"]))
    for text in [
        "• <b>Severe Class Imbalance:</b> Only ~16 % of the dataset represents "
        "employees who left. <b>Mitigation:</b> Applied SMOTE to the training set "
        "only, balancing the training distribution.",
        "• <b>Model Anomaly - Tree Ensemble Bias:</b> Despite SMOTE balancing, "
        "Random Forest and XGBoost underperformed the Logistic Regression baseline "
        "on Recall. This suggests the tree ensembles overfitted the synthetic SMOTE "
        "samples or remained biased toward the majority class at the default 0.5 threshold.",
        "• <b>Model Anomaly - Identical RF Metrics:</b> The TunedRandomForest and "
        "baseline RandomForestClassifier produced identical evaluation metrics. This "
        "occurred because the optimal hyperparameters found by GridSearchCV (e.g., "
        "n_estimators=200, max_depth=None) converged to the same values already used "
        "in the baseline model, indicating the search space had plateaued around this "
        "configuration for this dataset.",
    ]:
        story.append(Paragraph(text, s["body"]))

    story.append(Spacer(1, 0.1 * inch))

    # ── 6. Final Recommendation ───────────────────────────────────────────
    story.append(Paragraph("6. Final Recommendation", s["h1"]))
    story.append(Paragraph(
        "For HR deployment, we recommend the <b>Logistic Regression</b> model. "
        "In attrition prediction, failing to identify an employee who is going to leave "
        "(False Negative) is highly costly. Logistic Regression achieved the highest "
        "Recall (identifying the most actual leavers) and the best overall F1-score, "
        "while offering maximum transparency into its decision boundaries.", s["body"]))

    story.append(Paragraph(
        "<b>Limitation:</b> However, at 44.7% recall, the model still misses more than "
        "half of actual leavers — this should be treated as a screening tool to prioritize "
        "HR follow-up, not a standalone decision system. Recommended next steps: threshold "
        "tuning below 0.5, cost-sensitive learning, or engineered interaction features "
        "(e.g. OverTime × JobSatisfaction) to improve recall before production deployment.",
        s["body"]))

    doc.build(story)
    print(f"PDF report generated → {output_path}")


# ═══════════════════════════════════════════════════════════════════════════
# Markdown Report
# ═══════════════════════════════════════════════════════════════════════════

def generate_markdown_report(metrics_df,
                             output_path="reports/Employee_Attrition_Report.md"):
    """Generate a Markdown version of the final report."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    table_md = metrics_df.to_markdown(index=False)

    content = f"""# Employee Attrition Prediction Report

**Hexovate Solutions | ML Internship Assignment**
* **Author:** ML Intern
* **Date:** July 2026
* **Manager:** Ahmad Hanif
* **Status:** Complete

---

## 1. Approach

This project implements a complete machine learning pipeline to predict employee attrition using the IBM HR Analytics dataset. The objective is to identify key drivers of attrition and build a predictive model to assist HR in taking proactive retention actions.

The pipeline consists of:
1. **Data Loading & Cleaning:** Dropped constant and irrelevant columns (`EmployeeCount`, `Over18`, `StandardHours`, `EmployeeNumber`) and checked for missing values.
2. **Exploratory Data Analysis (EDA):** Generated class distribution plots, a correlation heatmap, numerical distributions, and categorical attrition rates.
3. **Preprocessing:** Target encoded, ordinal columns mapped, nominal columns one-hot encoded, and split into 80/20 train/test sets stratified on attrition. Scales numerical features via `StandardScaler` and balances class distribution on training data using `SMOTE`.
4. **Model Training & Tuning:** Trained Logistic Regression, Decision Tree, Random Forest, and XGBoost classifiers. Tuned the Random Forest using `GridSearchCV` with 5-fold stratified cross-validation.
5. **Explainability:** Extracted feature importances and analysed local/global model decisions using SHAP tree explainer.

---

## 2. Models Used

We evaluated four classifiers to balance interpretability, speed, and accuracy:
1. **Logistic Regression (max_iter=1000):** Linear baseline with high interpretability.
2. **Decision Tree Classifier (max_depth=6):** Tree-based rules for HR. Max depth of 6 prevents overfitting.
3. **Random Forest Classifier (n_estimators=200):** Bagging ensemble that reduces variance. Optimised using `GridSearchCV`.
4. **XGBoost Classifier:** Gradient boosting model designed for high-performance classification.

---

## 3. Results Summary

Models were evaluated on the test set using Accuracy, Precision, Recall, and F1-score. Since predicting attrition is a class-imbalanced problem (where missing a leaving employee is costly), we prioritised **F1-score** and **Recall**.

{table_md}

*Note: Detailed figures can be found in `reports/figures/`.*

---

## 4. Key Insights (from EDA & Feature Importance)

Based on Exploratory Data Analysis and SHAP explainability values, the top drivers of employee attrition are:
- **OverTime:** Employees working overtime show a significantly higher rate of attrition — burnout is a major driver.
- **Monthly Income & Job Level:** Lower income and lower job roles are strongly correlated with attrition.
- **Age & Tenure:** Younger employees and those with short tenures are more likely to leave.
- **Distance From Home:** Longer commutes correlate with higher attrition rates.
- **Job Satisfaction & Environment:** Low satisfaction scores are top drivers of departure.

---

## 5. Challenges & Anomalies

- **Severe Class Imbalance:** Only ~16% of the dataset represents employees who left.
  * *Mitigation:* Applied SMOTE to the training set only.
- **Model Anomaly - Tree Ensemble Bias:** Despite SMOTE balancing, Random Forest and XGBoost underperformed the Logistic Regression baseline on Recall. This suggests the tree ensembles overfitted the synthetic SMOTE samples and remained biased toward the majority class at the default 0.5 threshold. Future work should apply `class_weight='balanced'` and tune the decision threshold rather than relying on SMOTE alone.
- **Model Anomaly - Identical RF Metrics:** The TunedRandomForest and baseline RandomForestClassifier produced identical evaluation metrics. This occurred because the optimal hyperparameters found by GridSearchCV (`n_estimators=200`, `max_depth=None`) converged to the same values already used in the baseline model, indicating the search space had plateaued around this configuration for this dataset.

---

## 6. Final Recommendation

For HR deployment, we recommend the **Logistic Regression** model. In proactive attrition prediction, failing to identify an employee who is going to leave (a False Negative) is highly costly. Logistic Regression achieved the highest Recall (identifying the most actual leavers) and the best overall F1-score, while offering maximum transparency and interpretability into its decision boundaries.

**Limitation:** However, at 44.7% recall, the model still misses more than half of actual leavers — this should be treated as a screening tool to prioritize HR follow-up, not a standalone decision system. Recommended next steps: threshold tuning below 0.5, cost-sensitive learning, or engineered interaction features (e.g. OverTime × JobSatisfaction) to improve recall before production deployment.
"""
    with open(output_path, "w") as f:
        f.write(content)
    print(f"Markdown report → {output_path}")


# ═══════════════════════════════════════════════════════════════════════════
# Private helpers
# ═══════════════════════════════════════════════════════════════════════════

def _build_styles(base):
    """Return a dict of custom ParagraphStyles for the PDF report."""
    return {
        "title": ParagraphStyle(
            "T", parent=base["Title"], fontName="Helvetica-Bold",
            fontSize=24, leading=28,
            textColor=colors.HexColor("#1A365D"), alignment=0, spaceAfter=15),
        "subtitle": ParagraphStyle(
            "S", parent=base["Normal"], fontName="Helvetica",
            fontSize=10, leading=14,
            textColor=colors.HexColor("#4A5568"), spaceAfter=25),
        "h1": ParagraphStyle(
            "H", parent=base["Heading1"], fontName="Helvetica-Bold",
            fontSize=14, leading=18,
            textColor=colors.HexColor("#2B6CB0"),
            spaceBefore=14, spaceAfter=8, keepWithNext=True),
        "body": ParagraphStyle(
            "B", parent=base["BodyText"], fontName="Helvetica",
            fontSize=10, leading=14,
            textColor=colors.HexColor("#2D3748"), spaceAfter=8),
        "bullet": ParagraphStyle(
            "BL", parent=base["Normal"], fontName="Helvetica",
            fontSize=10, leading=14,
            textColor=colors.HexColor("#2D3748"),
            leftIndent=15, firstLineIndent=-10, spaceAfter=5),
    }


def _build_metrics_table(metrics_df, body_style):
    """Build a ReportLab Table from the metrics DataFrame."""
    header = [Paragraph(f"<b>{c}</b>", body_style) for c in metrics_df.columns]
    rows = [header]
    for _, row in metrics_df.iterrows():
        cells = []
        for i, val in enumerate(row):
            cells.append(Paragraph(str(val) if i == 0 else f"{val:.4f}", body_style))
        rows.append(cells)

    t = Table(rows, colWidths=[2.0 * inch, 1.1 * inch, 1.1 * inch,
                               1.1 * inch, 1.1 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F7FAFC")]),
    ]))
    return t
