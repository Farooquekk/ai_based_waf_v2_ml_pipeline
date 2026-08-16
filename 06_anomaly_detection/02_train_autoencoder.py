"""
AIWAF - Phase 6.2: Deep Autoencoder Anomaly Detector

Trains an MLP Autoencoder on benign baseline traffic (X_normal_only.npy).
Calculates reconstruction error (Mean Squared Error).
Requests exceeding the 97th percentile reconstruction threshold are flagged as zero-day attacks.
"""

import json
import os
import sys
import time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
REPORTS_DIR = SCRIPT_DIR
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

RANDOM_STATE = 42

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#495057",
    "axes.linewidth": 0.9,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.color": "#212529",
    "ytick.color": "#212529",
    "text.color": "#212529",
    "grid.color": "#dee2e6",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "font.family": "serif",
})


def train_autoencoder():
    print("Loading data for Autoencoder Anomaly Detector...")
    X_normal = np.load(os.path.join(MODELS_DIR, "X_normal_only.npy"))
    X_val = np.load(os.path.join(MODELS_DIR, "X_val.npy"))
    y_val = np.load(os.path.join(MODELS_DIR, "y_val.npy"))
    X_test = np.load(os.path.join(MODELS_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(MODELS_DIR, "y_test.npy"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))

    print(f"Training Autoencoder on {len(X_normal):,} normal samples (Architecture: 75 -> 32 -> 16 -> 32 -> 75)...")
    
    # Bottleneck architecture for reconstruction compression
    autoencoder = MLPRegressor(
        hidden_layer_sizes=(32, 16, 32),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=256,
        learning_rate="adaptive",
        learning_rate_init=1e-3,
        max_iter=250,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=RANDOM_STATE,
    )

    t0 = time.time()
    autoencoder.fit(X_normal, X_normal)
    train_time = time.time() - t0
    print(f"  Autoencoder trained in {train_time:.2f}s")

    # Compute baseline reconstruction error on validation set to set threshold
    val_recon = autoencoder.predict(X_val)
    val_mse = np.mean(np.power(X_val - val_recon, 2), axis=1)
    
    # 97th percentile of normal reconstruction error acts as cutoff
    val_norm_mse = val_mse[y_val == 0]
    threshold = float(np.percentile(val_norm_mse, 97))
    print(f"  Calculated Dynamic Anomaly Threshold (97th percentile): {threshold:.4f}")

    # Evaluate on Test Partition
    test_recon = autoencoder.predict(X_test)
    test_mse = np.mean(np.power(X_test - test_recon, 2), axis=1)
    y_pred = (test_mse > threshold).astype(int)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, test_mse)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    fpr = fp / max(fp + tn, 1)

    print(f"\nAutoencoder Test Set Performance:")
    print(f"  Acc={acc:.4f} | Prec={prec:.4f} | Rec={rec:.4f} | F1={f1:.4f} | AUC={auc:.4f} | FPR={fpr:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Anomalous"], zero_division=0))

    # Visualization
    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.suptitle("Deep Autoencoder Reconstruction Error (MSE)", fontsize=11, fontweight="bold")
    ax.hist(test_mse[y_test == 0], bins=60, alpha=0.65, density=True, color="#2b8a3e", label="Normal Traffic", edgecolor="#343a40", linewidth=0.5)
    ax.hist(test_mse[y_test == 1], bins=60, alpha=0.65, density=True, color="#c92a2a", label="Anomalous Traffic", edgecolor="#343a40", linewidth=0.5)
    ax.axvline(threshold, color="#212529", linestyle="--", linewidth=1.2, label=f"Threshold ({threshold:.3f})")
    ax.set_xlabel("Reconstruction Mean Squared Error (MSE)")
    ax.set_ylabel("Probability Density")
    ax.set_xlim(0, np.percentile(test_mse, 99))
    ax.legend(frameon=True)
    ax.grid(axis="y")
    plt.tight_layout()
    
    out_img = os.path.join(REPORTS_DIR, "20_autoencoder_reconstruction.png")
    plt.savefig(out_img, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_img}")

    # Save Pipeline and threshold metadata
    pipeline = Pipeline([("scaler", scaler), ("model", autoencoder)])
    model_path = os.path.join(MODELS_DIR, "autoencoder.pkl")
    joblib.dump(pipeline, model_path, compress=3)
    
    meta = {"threshold": threshold, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "auc": auc, "fpr": fpr}
    with open(os.path.join(REPORTS_DIR, "autoencoder_metrics.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[✓] Saved compressed Autoencoder pipeline -> {model_path}")


if __name__ == "__main__":
    train_autoencoder()