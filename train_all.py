"""
train_all.py
Run this ONCE after downloading the dataset to train all models.
Usage: python train_all.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.preprocessing import get_train_test
from src.models import (
    train_decision_tree,
    train_clustering,
    train_linear_regression,
)
from src.utils import save_metrics


def main():
    print("=" * 50)
    print("  Smart Agriculture - Training Pipeline")
    print("=" * 50)

    print("\n[1/4] Loading and preprocessing data...")
    X_train, X_test, y_train, y_test, scaler, le, feature_names = get_train_test()
    class_names = list(le.classes_)
    print(f"      Train samples: {len(X_train)} | Test samples: {len(X_test)}")
    print(f"      Features: {feature_names}")
    print(f"      Crops: {len(class_names)}")

    print("\n[2/4] Training Decision Tree Classifier...")
    dt, dt_metrics = train_decision_tree(
        X_train, X_test, y_train, y_test, feature_names, class_names
    )

    print("\n[3/4] Training KMeans + KNN Clustering...")
    km, knn, cluster_metrics = train_clustering(X_train, X_test, n_clusters=4)

    print("\n[4/4] Training Linear Regression (yield prediction)...")
    lr, lr_metrics, _, _ = train_linear_regression(X_train, X_test, y_train, y_test)

    all_metrics = {
        "decision_tree": dt_metrics,
        "clustering": cluster_metrics,
        "linear_regression": lr_metrics,
    }
    save_metrics(all_metrics)

    print("\n" + "=" * 50)
    print("  TRAINING COMPLETE")
    print("=" * 50)
    print(f"\nDecision Tree  | Accuracy: {dt_metrics['accuracy']:.4f} | "
          f"Precision: {dt_metrics['precision']:.4f} | "
          f"Recall: {dt_metrics['recall']:.4f} | "
          f"F1: {dt_metrics['f1']:.4f}")
    print(f"KMeans         | Silhouette (train): {cluster_metrics['silhouette_train']:.4f} | "
          f"Silhouette (test): {cluster_metrics['silhouette_test']:.4f}")
    print(f"Linear Reg     | RMSE: {lr_metrics['RMSE']:.4f} | "
          f"MAE: {lr_metrics['MAE']:.4f} | "
          f"R2: {lr_metrics['R2']:.4f}")
    print("\nModels saved in: models/")
    print("Plots  saved in: results/")
    print("Metrics saved  : results/metrics.json")
    print("\nNow run: python src/gui.py")


if __name__ == "__main__":
    main()
