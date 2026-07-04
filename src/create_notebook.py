import json
import os

def create_notebook():
    notebook_content = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Employee Attrition Prediction — Machine Learning Pipeline\n",
                    "**Hexovate Solutions | ML Internship Assignment | Manager: Ahmad Hanif**\n",
                    "\n",
                    "This notebook implements an end-to-end machine learning pipeline to predict employee attrition using the Kaggle IBM HR Analytics dataset. The goal is to build, tune, evaluate, and explain various classification models to identify key factors behind employee turnover."
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 1. Environment Setup & Directory Setup\n",
                    "We append the `src/` directory to the system path to import our custom preprocessing, training, evaluation, and explanation modules."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os\n",
                    "import sys\n",
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "\n",
                    "# Append src/ directory\n",
                    "sys.path.append(os.path.abspath('../src'))\n",
                    "\n",
                    "# Set plots to display inline\n",
                    "%matplotlib inline"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 2. Data Loading & Cleaning\n",
                    "We import `load_and_clean` from `src.data_loader` which:\n",
                    "- Loads the IBM HR Analytics Employee Attrition CSV\n",
                    "- Drops constant or irrelevant columns (`EmployeeCount`, `Over18`, `StandardHours`, `EmployeeNumber`)\n",
                    "- Checks and reports missing values\n",
                    "- Returns the cleaned pandas DataFrame"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from data_loader import load_and_clean\n",
                    "\n",
                    "data_path = \"../data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv\"\n",
                    "df = load_and_clean(data_path)\n",
                    "df.head()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 3. Exploratory Data Analysis (EDA)\n",
                    "We run our EDA module to visualize classes, numeric features, categorical correlations, and save plots to `reports/figures/`. We then display them inline."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from eda import run_eda\n",
                    "from IPython.display import Image, display\n",
                    "\n",
                    "run_eda(df, output_dir=\"../reports/figures\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 3.1 Class Distribution"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "display(Image(filename=\"../reports/figures/class_distribution.png\"))"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "**Takeaway:** The dataset is highly imbalanced, with ~16.1% of employees having left the company (Yes) and 83.9% staying (No). This severe imbalance requires class-balancing techniques like SMOTE during training to prevent the models from biased predictions towards the majority class."
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 3.2 Correlation Heatmap"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "display(Image(filename=\"../reports/figures/correlation_heatmap.png\"))"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "**Takeaway:** There are strong correlations among work-related numeric variables, such as JobLevel and MonthlyIncome (0.95), and YearsAtCompany with YearsWithCurrManager (0.77) and YearsInCurrentRole (0.76). This indicates multicollinearity which linear models like Logistic Regression must handle, while tree ensembles are more robust to it."
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 3.3 Numerical Feature Distributions"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "display(Image(filename=\"../reports/figures/numerical_distributions.png\"))"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "**Takeaway:** Younger employees show higher attrition rates compared to older employees. Additionally, employees with lower monthly incomes, lower tenures, and those living farther from home show higher attrition rates, making these key risk factors."
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 3.4 Categorical Features vs Attrition Rates"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "display(Image(filename=\"../reports/figures/categorical_attrition_rates.png\"))"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "**Takeaway:** Employees working OverTime have a dramatically higher attrition rate (~30.5% vs ~10.4% for non-overtime). JobRoles like Sales Representatives show the highest attrition rate (~39.8%), and Single employees are more likely to leave compared to Married or Divorced peers."
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 4. Preprocessing Pipeline\n",
                    "We import `preprocess_data` from `src.preprocessing` which:\n",
                    "1. Encodes target 'Attrition' as binary (Yes=1, No=0)\n",
                    "2. One-hot encodes nominal columns, label-encodes ordinal columns\n",
                    "3. Scales numerical features using StandardScaler\n",
                    "4. Splits into train/test (80/20, stratified on Attrition)\n",
                    "5. Applies SMOTE to the training set only (never the test set) to address class imbalance"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from preprocessing import preprocess_data\n",
                    "\n",
                    "X_train, X_test, y_train, y_test, feature_names = preprocess_data(df)\n",
                    "print(f\"Final preprocessed train shape: {X_train.shape}\")\n",
                    "print(f\"Final preprocessed test shape: {X_test.shape}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 5. Model Training (All 4 Required Models)\n",
                    "We train four classifiers: Logistic Regression, Decision Tree, Random Forest, and XGBoost on X_train/y_train."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from models import train_baseline_models, tune_random_forest, save_model\n",
                    "\n",
                    "models = train_baseline_models(X_train, y_train)"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 6. Hyperparameter Tuning (GridSearchCV with 5-Fold Stratified CV)\n",
                    "We run GridSearchCV on the Random Forest classifier using 5-fold stratified cross-validation on the training set, scoring based on F1-score."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "best_rf = tune_random_forest(X_train, y_train)\n",
                    "models[\"TunedRandomForest\"] = best_rf\n",
                    "\n",
                    "# Save best model\n",
                    "save_model(best_rf, \"../models/best_model.pkl\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 7. Evaluation & Comparison Table\n",
                    "We evaluate all models on the test set, creating a comparison table and comparison charts."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from evaluate import evaluate_models\n",
                    "\n",
                    "metrics_df = evaluate_models(models, X_test, y_test, output_dir=\"../reports/figures\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 7.1 Model Metrics Bar Chart"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "display(Image(filename=\"../reports/figures/model_comparison_chart.png\"))"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 7.2 ROC Curves Comparison"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "display(Image(filename=\"../reports/figures/roc_curves_comparison.png\"))"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 8. Feature Importance & Interpretation\n",
                    "We plot feature importances for Random Forest and XGBoost, and generate a SHAP summary plot for the best model."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from explain import plot_feature_importances, generate_shap_explanation\n",
                    "\n",
                    "plot_feature_importances(models[\"RandomForestClassifier\"], models[\"XGBClassifier\"], feature_names, output_dir=\"../reports/figures\")\n",
                    "generate_shap_explanation(best_rf, X_test, feature_names, output_dir=\"../reports/figures\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 8.1 Random Forest & XGBoost Importances"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "display(Image(filename=\"../reports/figures/feature_importance_rf.png\"))\n",
                    "display(Image(filename=\"../reports/figures/feature_importance_xgb.png\"))"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 8.2 SHAP Explanations"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "display(Image(filename=\"../reports/figures/shap_summary_plot.png\"))"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 9. Final PDF & Markdown Report Generation\n",
                    "We compile our final 2-3 page report in both Markdown and PDF formats."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from generate_report import create_pdf_report, generate_markdown_report\n",
                    "\n",
                    "create_pdf_report(metrics_df, output_path=\"../reports/Employee_Attrition_Report.pdf\")\n",
                    "generate_markdown_report(metrics_df, output_path=\"../reports/Employee_Attrition_Report.md\")\n",
                    "print(\"Report generation complete!\")"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    os.makedirs(os.path.dirname("notebooks/"), exist_ok=True)
    with open("notebooks/attrition_pipeline.ipynb", "w") as f:
        json.dump(notebook_content, f, indent=2)
    print("Notebook notebooks/attrition_pipeline.ipynb created successfully.")

if __name__ == "__main__":
    create_notebook()
