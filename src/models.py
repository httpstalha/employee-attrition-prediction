"""
models.py — Baseline model training, GridSearchCV tuning, and model persistence.
"""

import os
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from xgboost import XGBClassifier


def train_baseline_models(X_train, y_train, random_state=42):
    """
    Train four baseline classifiers and return a dict of fitted models.
    """
    print("Training baseline models...")

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, random_state=random_state),
        "DecisionTreeClassifier": DecisionTreeClassifier(
            max_depth=6, random_state=random_state),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200, random_state=random_state),
        "XGBClassifier": XGBClassifier(
            eval_metric="logloss", random_state=random_state),
    }

    fitted = {}
    for name, model in models.items():
        print(f"  Fitting {name}...")
        model.fit(X_train, y_train)
        fitted[name] = model

    print("Baseline training completed.")
    return fitted


def tune_random_forest(X_train, y_train, random_state=42):
    """
    GridSearchCV over RandomForest with 5-fold stratified CV, scoring on F1.
    Returns the best estimator.
    """
    print("Running GridSearchCV for Random Forest...")

    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [6, 8, 10, None],
        "min_samples_split": [2, 5, 10],
    }

    grid = GridSearchCV(
        estimator=RandomForestClassifier(random_state=random_state),
        param_grid=param_grid,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state),
        scoring="f1",
        n_jobs=-1,
        verbose=1,
    )
    grid.fit(X_train, y_train)

    print(f"Best params : {grid.best_params_}")
    print(f"Best CV F1  : {grid.best_score_:.4f}")
    return grid.best_estimator_


def save_model(model, filepath="models/best_model.pkl"):
    """Persist a fitted model to disk."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "wb") as f:
        pickle.dump(model, f)
    print(f"Model saved → {filepath}")
