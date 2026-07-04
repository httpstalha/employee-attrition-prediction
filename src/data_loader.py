"""
data_loader.py — Downloads and cleans the IBM HR Analytics Employee Attrition dataset.
"""

import os
import urllib.request
import pandas as pd


DATASET_URL = (
    "https://raw.githubusercontent.com/AtharvaKate2001/"
    "IBM-HR-Analytics-Employee-Attrition-Performance/main/"
    "WA_Fn-UseC_-HR-Employee-Attrition.csv"
)

COLS_TO_DROP = ["EmployeeCount", "Over18", "StandardHours", "EmployeeNumber"]


def download_dataset(target_path="data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv"):
    """Download the dataset from a public GitHub mirror if not already present."""
    os.makedirs(os.path.dirname(target_path), exist_ok=True)

    if os.path.exists(target_path):
        print(f"Dataset already exists at {target_path}")
        return

    print(f"Downloading dataset to {target_path}...")
    try:
        urllib.request.urlretrieve(DATASET_URL, target_path)
        print("Download completed successfully.")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        raise


def load_and_clean(path="data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv"):
    """
    Load the CSV, drop constant/irrelevant columns, report missing values,
    and return a cleaned DataFrame.
    """
    if not os.path.exists(path):
        download_dataset(path)

    print(f"Loading data from: {path}")
    df = pd.read_csv(path)
    print(f"Initial shape: {df.shape}")

    # Report missing values
    missing = df.isnull().sum().sum()
    print(f"Total missing values: {missing}")
    if missing > 0:
        print(df.isnull().sum()[df.isnull().sum() > 0])

    # Drop constant / irrelevant columns
    existing = [c for c in COLS_TO_DROP if c in df.columns]
    df = df.drop(columns=existing)
    print(f"Dropped columns: {existing}")
    print(f"Cleaned shape: {df.shape}")

    return df
