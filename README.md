# Employee Attrition Prediction ML Pipeline

**Hexovate Solutions | ML Internship Assignment | Manager: Ahmad Hanif**

A production-grade machine learning pipeline to predict employee attrition using the **IBM HR Analytics Employee Attrition & Performance** dataset. Features modular code, GridSearchCV tuning, SHAP explainability, and auto-generated PDF reports.

---

## Project Structure

```
employee-attrition-prediction/
│
├── Makefile                  # One-command project runner
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── .gitignore
│
├── src/                      # Pipeline modules
│   ├── __init__.py
│   ├── data_loader.py        # Download, load, and clean raw data
│   ├── eda.py                # Exploratory Data Analysis plots
│   ├── preprocessing.py      # Encode, split, scale, SMOTE
│   ├── models.py             # Train baselines + GridSearchCV tuning
│   ├── evaluate.py           # Metrics, confusion matrices, ROC curves
│   ├── explain.py            # Feature importances + SHAP explanations
│   ├── generate_report.py    # PDF & Markdown report compilation
│   ├── verify.py             # End-to-end pipeline runner & verifier
│   └── create_notebook.py    # Generates the Jupyter notebook
│
├── data/
│   ├── raw/                  # Downloaded CSV
│   └── processed/            # Cached train/test splits (.pkl)
│
├── models/
│   └── best_model.pkl        # Best tuned Random Forest model
│
├── notebooks/
│   └── attrition_pipeline.ipynb  # Full pipeline notebook
│
└── reports/
    ├── Employee_Attrition_Report.pdf
    ├── Employee_Attrition_Report.md
    └── figures/              # All generated plots
```

---

## Quick Start

```bash
# Run the full pipeline (setup → notebook → train → evaluate → report)
make

# Or step by step:
make setup      # Create venv & install dependencies
make notebook   # Generate Jupyter notebook
make run        # Execute the ML pipeline
make clean      # Remove all generated outputs
make help       # Show all commands
```

---

## Dataset

| Field | Value |
|-------|-------|
| **Name** | IBM HR Analytics Employee Attrition & Performance |
| **Source** | [Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) |
| **Rows** | 1,470 employees |
| **Target** | `Attrition` (Yes / No) |

---

## Model Performance

| Model | Accuracy | Precision | Recall | F1-score |
| :--- | :---: | :---: | :---: | :---: |
| **TunedRandomForest** | 0.8673 | 0.6552 | 0.4043 | 0.5000 |
| **XGBClassifier** | 0.8571 | 0.5897 | 0.4894 | 0.5349 |
| **LogisticRegression** | 0.8027 | 0.4286 | 0.7021 | 0.5323 |
| **DecisionTreeClassifier** | 0.7789 | 0.3800 | 0.4043 | 0.3918 |

*Exact metrics may vary based on random seeds. We prioritise F1-score and Recall since false negatives (failing to identify employees about to leave) are highly expensive for HR.*

---

## Key Business Insights

1. **Burnout (OverTime):** ~30.5% attrition rate for overtime workers vs ~10.4% for non-overtime. Introduce overtime caps or compensation restructuring.
2. **Financial Incentives:** Lower monthly income and entry-level roles (e.g. Sales Representative) are primary attrition indicators.
3. **Tenure & Manager Relationships:** Attrition is concentrated among new hires and those under their current manager for < 1 year. Improve onboarding programmes.
4. **Workplace Culture:** Low job satisfaction and poor work environment ratings significantly increase departure rates.

---

## Requirements

- Python 3.10+
- Dependencies listed in `requirements.txt`
