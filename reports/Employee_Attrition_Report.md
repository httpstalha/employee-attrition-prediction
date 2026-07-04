# Employee Attrition Prediction Report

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

| Model                  |   Accuracy |   Precision |   Recall |   F1-score |
|:-----------------------|-----------:|------------:|---------:|-----------:|
| LogisticRegression     |   0.819728 |    0.4375   | 0.446809 |   0.442105 |
| XGBClassifier          |   0.853741 |    0.6      | 0.255319 |   0.358209 |
| DecisionTreeClassifier |   0.738095 |    0.241379 | 0.297872 |   0.266667 |
| RandomForestClassifier |   0.816327 |    0.347826 | 0.170213 |   0.228571 |
| TunedRandomForest      |   0.816327 |    0.347826 | 0.170213 |   0.228571 |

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
