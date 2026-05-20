"""
src/preprocessing.py
Data Engineering Layer - loads, cleans, and prepares the crop dataset.

Dataset columns:
    N       - Nitrogen content in soil (kg/ha)
    P       - Phosphorous content in soil (kg/ha)
    K       - Potassium content in soil (kg/ha)
    temperature - Temperature in Celsius
    humidity    - Relative humidity in %
    ph          - Soil pH value
    rainfall    - Rainfall in mm
    label       - Crop name (target for classification)
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

DATA_PATH = os.path.join("data", "crop_recommendation.csv")
SCALER_PATH = os.path.join("models", "scaler.joblib")
ENCODER_PATH = os.path.join("models", "label_encoder.joblib")

FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COL = "label"


def load_raw() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. "
            "Run: python download_dataset.py"
        )
    df = pd.read_csv(DATA_PATH)
    return df


def inspect(df: pd.DataFrame) -> dict:
    """Return a summary dict for logging/reporting."""
    return {
        "shape": df.shape,
        "missing": df.isnull().sum().to_dict(),
        "dtypes": df.dtypes.to_dict(),
        "label_counts": df[TARGET_COL].value_counts().to_dict(),
    }


def remove_outliers_iqr(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Remove rows where any feature is beyond 3*IQR fence."""
    mask = pd.Series([True] * len(df), index=df.index)
    for col in cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 3 * IQR
        upper = Q3 + 3 * IQR
        mask = mask & df[col].between(lower, upper)
    return df[mask].reset_index(drop=True)


def preprocess(df: pd.DataFrame, fit: bool = True):
    """
    Clean and encode the dataframe.

    Args:
        df:  Raw dataframe.
        fit: If True, fit and save scaler + encoder. 
             If False, load saved artifacts (inference mode).

    Returns:
        X_scaled  : numpy array of scaled features
        y_encoded : numpy array of encoded labels  (None if no label col)
        scaler    : fitted StandardScaler
        le        : fitted LabelEncoder
        feature_names : list of feature column names
    """
    os.makedirs("models", exist_ok=True)

    # 1. Missing value imputation (median for numerics)
    for col in FEATURE_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # 2. Outlier treatment (only during training)
    if fit:
        df = remove_outliers_iqr(df, FEATURE_COLS)

    X = df[FEATURE_COLS].values

    # 3. Feature scaling
    if fit:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        joblib.dump(scaler, SCALER_PATH)
    else:
        scaler = joblib.load(SCALER_PATH)
        X_scaled = scaler.transform(X)

    # 4. Label encoding
    y_encoded = None
    le = LabelEncoder()
    if TARGET_COL in df.columns:
        y_raw = df[TARGET_COL].values
        if fit:
            y_encoded = le.fit_transform(y_raw)
            joblib.dump(le, ENCODER_PATH)
        else:
            le = joblib.load(ENCODER_PATH)
            y_encoded = le.transform(y_raw)
    else:
        if not fit:
            le = joblib.load(ENCODER_PATH)

    return X_scaled, y_encoded, scaler, le, FEATURE_COLS


def get_train_test(test_size: float = 0.2, random_state: int = 42):
    """
    Full pipeline: load -> preprocess -> split.
    Returns X_train, X_test, y_train, y_test, scaler, le, feature_names
    """
    df = load_raw()
    X_scaled, y_encoded, scaler, le, feature_names = preprocess(df, fit=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
    )
    return X_train, X_test, y_train, y_test, scaler, le, feature_names


if __name__ == "__main__":
    df = load_raw()
    info = inspect(df)
    print("Shape:", info["shape"])
    print("Missing values:", info["missing"])
    print("Unique crops:", len(info["label_counts"]))
    X_train, X_test, y_train, y_test, scaler, le, feats = get_train_test()
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print("Features:", feats)
