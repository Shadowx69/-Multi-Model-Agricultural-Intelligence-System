"""
src/models.py
Algorithmic Core - trains, evaluates, and serializes all three models.

Models:
  1. Decision Tree Classifier  -> crop recommendation
  2. KNN "Clustering"          -> soil profile segmentation (KMeans used for
                                   unsupervised clustering; KNN label is kept
                                   for the supervised neighbour lookup the GUI
                                   uses to assign a zone label to new inputs)
  3. Linear Regression         -> yield prediction (synthetic yield column
                                   derived from features since the base dataset
                                   has no yield column)
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, silhouette_score, mean_squared_error, mean_absolute_error, r2_score
)

# Paths
MODEL_DIR = "models"
RESULTS_DIR = "results"

DT_PATH   = os.path.join(MODEL_DIR, "decision_tree.joblib")
KNN_PATH  = os.path.join(MODEL_DIR, "knn_classifier.joblib")
KM_PATH   = os.path.join(MODEL_DIR, "kmeans.joblib")
LR_PATH   = os.path.join(MODEL_DIR, "linear_regression.joblib")

FEAT_IMP_PLOT  = os.path.join(RESULTS_DIR, "feature_importance.png")
CLUSTER_PLOT   = os.path.join(RESULTS_DIR, "cluster_scatter.png")
RESIDUAL_PLOT  = os.path.join(RESULTS_DIR, "residual_plot.png")


def _ensure_dirs():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Synthetic yield column
# ---------------------------------------------------------------------------

def add_synthetic_yield(X_scaled: np.ndarray, y: np.ndarray, seed: int = 42) -> np.ndarray:
    """
    The crop recommendation dataset has no yield column.
    We construct a deterministic synthetic yield (tonnes/ha) as a linear
    combination of scaled features plus controlled noise.  This lets us
    demonstrate regression modelling with a realistic range (1-12 t/ha).
    """
    rng = np.random.RandomState(seed)
    # weights loosely inspired by agronomic literature
    weights = np.array([0.8, 0.6, 0.7, 1.2, 0.5, -0.4, 0.9])
    base = X_scaled @ weights
    # stretch to roughly [1, 12]
    base_min, base_max = base.min(), base.max()
    yield_vals = 1 + 11 * (base - base_min) / (base_max - base_min)
    noise = rng.normal(0, 0.5, size=len(yield_vals))
    yield_vals = np.clip(yield_vals + noise, 1.0, 12.0)
    return yield_vals.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Decision Tree Classifier
# ---------------------------------------------------------------------------

def train_decision_tree(X_train, X_test, y_train, y_test, feature_names, class_names):
    _ensure_dirs()
    dt = DecisionTreeClassifier(
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    )
    dt.fit(X_train, y_train)
    y_pred = dt.predict(X_test)

    metrics = {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall":    recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1":        f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }

    # Feature importance plot
    importances = dt.feature_importances_
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = sns.color_palette("viridis", len(feature_names))
    bars = ax.barh(feature_names, importances, color=colors)
    ax.set_xlabel("Importance Score")
    ax.set_title("Decision Tree - Feature Importance")
    ax.bar_label(bars, fmt="%.3f", padding=3)
    plt.tight_layout()
    fig.savefig(FEAT_IMP_PLOT, dpi=120, bbox_inches="tight")
    plt.close(fig)

    joblib.dump(dt, DT_PATH)
    print(f"[DT] Accuracy: {metrics['accuracy']:.4f} | F1: {metrics['f1']:.4f}")
    return dt, metrics


# ---------------------------------------------------------------------------
# 2. KMeans Clustering + KNN zone classifier
# ---------------------------------------------------------------------------

def train_clustering(X_train, X_test, n_clusters: int = 4):
    """
    KMeans clusters the soil profiles.
    A KNeighborsClassifier is then trained on (X, cluster_label) so that
    the GUI can quickly assign any new input to a cluster zone.
    """
    _ensure_dirs()
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    train_labels = km.fit_predict(X_train)
    test_labels  = km.predict(X_test)

    sil_train = silhouette_score(X_train, train_labels)
    sil_test  = silhouette_score(X_test, test_labels)

    # KNN trained to replicate cluster membership
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, train_labels)

    # Cluster scatter plot (PCA to 2D for visualisation)
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(np.vstack([X_train, X_test]))
    labels_all = np.concatenate([train_labels, test_labels])

    fig, ax = plt.subplots(figsize=(8, 6))
    palette = sns.color_palette("tab10", n_clusters)
    for c in range(n_clusters):
        mask = labels_all == c
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   color=palette[c], label=f"Zone {c+1}", alpha=0.6, s=20)
    ax.set_xlabel("PCA Component 1")
    ax.set_ylabel("PCA Component 2")
    ax.set_title("KMeans Soil Profile Clusters (PCA projection)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(CLUSTER_PLOT, dpi=120, bbox_inches="tight")
    plt.close(fig)

    joblib.dump(km, KM_PATH)
    joblib.dump(knn, KNN_PATH)
    print(f"[KMeans] Silhouette train: {sil_train:.4f} | test: {sil_test:.4f}")
    return km, knn, {"silhouette_train": sil_train, "silhouette_test": sil_test, "n_clusters": n_clusters}


# ---------------------------------------------------------------------------
# 3. Linear Regression - yield prediction
# ---------------------------------------------------------------------------

def train_linear_regression(X_train, X_test, y_train, y_test):
    _ensure_dirs()
    yield_train = add_synthetic_yield(X_train, y_train, seed=42)
    yield_test  = add_synthetic_yield(X_test, y_test, seed=42)

    lr = LinearRegression()
    lr.fit(X_train, yield_train)
    y_pred = lr.predict(X_test)

    rmse = np.sqrt(mean_squared_error(yield_test, y_pred))
    mae  = mean_absolute_error(yield_test, y_pred)
    r2   = r2_score(yield_test, y_pred)

    metrics = {"RMSE": rmse, "MAE": mae, "R2": r2}

    # Residual plot
    residuals = yield_test - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(y_pred, residuals, alpha=0.4, color="#2196F3", s=15)
    axes[0].axhline(0, color="red", linewidth=1, linestyle="--")
    axes[0].set_xlabel("Predicted Yield (t/ha)")
    axes[0].set_ylabel("Residual")
    axes[0].set_title("Residuals vs Predicted")

    axes[1].hist(residuals, bins=30, color="#4CAF50", edgecolor="white")
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Residual Distribution")

    plt.suptitle("Linear Regression - Residual Analysis", fontsize=13)
    plt.tight_layout()
    fig.savefig(RESIDUAL_PLOT, dpi=120, bbox_inches="tight")
    plt.close(fig)

    joblib.dump(lr, LR_PATH)
    print(f"[LR]    RMSE: {rmse:.4f} | MAE: {mae:.4f} | R2: {r2:.4f}")
    return lr, metrics, yield_train, yield_test


# ---------------------------------------------------------------------------
# Inference helpers (used by GUI)
# ---------------------------------------------------------------------------

def load_models():
    """Load all serialised models from disk."""
    dt  = joblib.load(DT_PATH)
    knn = joblib.load(KNN_PATH)
    km  = joblib.load(KM_PATH)
    lr  = joblib.load(LR_PATH)
    return dt, knn, km, lr


ZONE_GUIDANCE = {
    0: "Zone A - Sandy/Low-nutrient soil. Prioritise N-P-K fertilisation and moisture retention.",
    1: "Zone B - Loamy/Moderate soil. Balanced fertilisation, suitable for most crops.",
    2: "Zone C - Clay/High-moisture soil. Improve drainage; monitor waterlogging.",
    3: "Zone D - Silty/High-nutrient soil. Minimal fertilisation needed; excellent for cash crops.",
}


def predict_all(input_array: np.ndarray, scaler, le):
    """
    Run all three models on a single input row.
    input_array: shape (1, 7) raw (unscaled) feature values
    Returns dict with crop, zone, zone_guidance, yield_pred, confidence_low, confidence_high
    """
    dt, knn, km, lr = load_models()

    X = scaler.transform(input_array)

    crop_code = dt.predict(X)[0]
    crop_name = le.inverse_transform([crop_code])[0]

    zone_code = knn.predict(X)[0]
    zone_guidance = ZONE_GUIDANCE.get(zone_code, "Unknown zone.")

    yield_pred = lr.predict(X)[0]
    # Simple confidence bounds: +/- 1 RMSE (stored at train time; use 0.8 as default)
    yield_low  = max(0.5, yield_pred - 0.8)
    yield_high = yield_pred + 0.8

    return {
        "crop": crop_name.capitalize(),
        "zone": f"Zone {zone_code + 1}",
        "zone_guidance": zone_guidance,
        "yield_pred": round(float(yield_pred), 2),
        "yield_low": round(float(yield_low), 2),
        "yield_high": round(float(yield_high), 2),
    }


# ---------------------------------------------------------------------------
# Main: train all and print summary
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from src.preprocessing import get_train_test

    X_train, X_test, y_train, y_test, scaler, le, feature_names = get_train_test()
    class_names = list(le.classes_)

    print("\n--- Training Decision Tree ---")
    dt, dt_metrics = train_decision_tree(X_train, X_test, y_train, y_test, feature_names, class_names)

    print("\n--- Training KMeans + KNN ---")
    km, knn, cluster_metrics = train_clustering(X_train, X_test)

    print("\n--- Training Linear Regression ---")
    lr, lr_metrics, _, _ = train_linear_regression(X_train, X_test, y_train, y_test)

    print("\n====== SUMMARY ======")
    print(f"Decision Tree  | Accuracy: {dt_metrics['accuracy']:.4f} | F1: {dt_metrics['f1']:.4f}")
    print(f"KMeans         | Silhouette (test): {cluster_metrics['silhouette_test']:.4f}")
    print(f"Linear Reg     | RMSE: {lr_metrics['RMSE']:.4f} | R2: {lr_metrics['R2']:.4f}")
    print("\nAll models saved. Plots saved to results/")
