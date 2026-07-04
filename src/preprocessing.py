"""
preprocessing.py — Feature engineering, train/test split, scaling, and SMOTE.
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


# Encoding maps
_OVERTIME_MAP = {"Yes": 1, "No": 0}
_TRAVEL_MAP = {"Non-Travel": 0, "Travel_Rarely": 1, "Travel_Frequently": 2}
_NOMINAL_COLS = ["Department", "EducationField", "Gender", "JobRole", "MaritalStatus"]


def preprocess_data(df, random_state=42):
    """
    Full preprocessing pipeline:
      1. Binary-encode target (Attrition) and OverTime.
      2. Ordinal-encode BusinessTravel.
      3. One-hot encode remaining nominal columns.
      4. 80/20 stratified train/test split.
      5. StandardScaler on numerical features (fit on train only).
      6. SMOTE on training set only (no data leakage).

    Returns (X_train, X_test, y_train, y_test, feature_names).
    """
    enc = df.copy()

    # --- Encode ---
    enc["Attrition"] = enc["Attrition"].map({"Yes": 1, "No": 0})

    if "OverTime" in enc.columns:
        enc["OverTime"] = enc["OverTime"].map(_OVERTIME_MAP)

    if "BusinessTravel" in enc.columns:
        enc["BusinessTravel"] = enc["BusinessTravel"].map(_TRAVEL_MAP)

    nominal = [c for c in _NOMINAL_COLS if c in enc.columns]
    enc = pd.get_dummies(enc, columns=nominal, drop_first=True, dtype=int)

    # --- Split features / target ---
    X = enc.drop(columns=["Attrition"])
    y = enc["Attrition"]
    feature_names = X.columns.tolist()

    # --- Train / Test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )
    print(f"Train shape: {X_train.shape}  |  Test shape: {X_test.shape}")
    print(f"Train class balance:\n{y_train.value_counts(normalize=True)}")
    print(f"Test  class balance:\n{y_test.value_counts(normalize=True)}")

    # --- Scale numerical features ---
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                if c in X_train.columns]
    print(f"Scaling {len(num_cols)} numerical features.")

    scaler = StandardScaler()
    X_train_s = X_train.copy()
    X_test_s = X_test.copy()
    X_train_s[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test_s[num_cols] = scaler.transform(X_test[num_cols])

    # --- SMOTE (train only) ---
    print("Applying SMOTE to training set...")
    smote = SMOTE(random_state=random_state)
    X_train_res, y_train_res = smote.fit_resample(X_train_s, y_train)
    print(f"Resampled train shape: {X_train_res.shape}")
    print(f"Resampled class balance:\n{y_train_res.value_counts(normalize=True)}")

    # --- Cache ---
    os.makedirs("data/processed", exist_ok=True)
    with open("data/processed/train_test_split.pkl", "wb") as f:
        pickle.dump((X_train_res, X_test_s, y_train_res, y_test, feature_names), f)

    return X_train_res, X_test_s, y_train_res, y_test, feature_names
