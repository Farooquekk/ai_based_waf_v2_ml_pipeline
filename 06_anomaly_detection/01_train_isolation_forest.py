"""
AIWAF - Phase 6.1: Isolation Forest Unsupervised Anomaly Detector

Trains an Isolation Forest strictly on benign baseline traffic (X_normal_only.npy)
to detect zero-day payload deviations without relying on attack signatures.
"""

import argparse
import importlib.util
import json
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# Resolve project paths dynamically
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
REPORTS_DIR = SCRIPT_DIR
TRAINING_REPORTS_DIR = os.path.join(PROJECT_ROOT, "05_training")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

RANDOM_STATE = 42

# Academic theme
ACADEMIC_COLORS = {
    "normal": "#2b8a3e",
    "anomalous": "#c92a2a",
    "iforest": "#7048e8",
    "supervised": "#1864ab",
    "text": "#212529",
    "grid": "#dee2e6",
    "bar_edge": "#343a40",
}

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#495057",
    "axes.linewidth": 0.9,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.color": ACADEMIC_COLORS["text"],
    "ytick.color": ACADEMIC_COLORS["text"],
    "text.color": ACADEMIC_COLORS["text"],
    "grid.color": ACADEMIC_COLORS["grid"],
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "font.family": "serif",
})


def load_training_data() -> tuple:
    print("Loading benign baseline, validation, and test sets...")
    normal_path = os.path.join(MODELS_DIR, "X_normal_only.npy")
    val_X_path = os.path.join(MODELS_DIR, "X_val.npy")
    val_y_path = os.path.join(MODELS_DIR, "y_val.npy")
    test_X_path = os.path.join(MODELS_DIR, "X_test.npy")
    test_y_path = os.path.join(MODELS_DIR, "y_test.npy")

    for p in [normal_path, val_X_path, val_y_path, test_X_path, test_y_path]:
        if not os.path.exists(p):
            sys.exit(f"Missing required file: {p}\nRun Phase 4 preprocessing first.")

    X_normal = np.load(normal_path)
    X_val = np.load(val_X_path)
    y_val = np.load(val_y_path)
    X_test = np.load(test_X_path)
    y_test = np.load(test_y_path)
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))

    print(f"  Benign Baseline Training: {len(X_normal):,} samples")
    print(f"  Validation Set:           {len(X_val):,} samples")
    print(f"  Test Set:                 {len(X_test):,} samples (Normal: {(y_test==0).sum():,}, Anomalous: {(y_test==1).sum():,})")

    return X_normal, X_val, y_val, X_test, y_test, scaler, feature_names


def load_logs_as_normal(log_path: str, scaler, feature_names: list) -> np.ndarray:
    if not os.path.exists(log_path):
        print(f"  [!] Log file not found: {log_path}")
        return np.array([])

    feat_script = os.path.join(PROJECT_ROOT, "03_features", "01_feature_engineering.py")
    spec = importlib.util.spec_from_file_location("feature_engineering", feat_script)
    fe_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fe_module)
    extractor_fn = getattr(fe_module, "extract_features_single_request", None)

    if extractor_fn is None:
        print("  [!] Could not load feature extraction module.")
        return np.array([])

    print(f"Loading normal traffic from logs: {log_path}")
    rows = []
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line.strip())
                if not entry.get("is_malicious", True):
                    raw_dict = {
                        "method": entry.get("method", "GET"),
                        "url": entry.get("url", ""),
                        "content": entry.get("body", ""),
                        "headers": entry.get("headers", {}),
                    }
                    feats = extractor_fn(raw_dict)
                    rows.append([feats.get(fn, 0.0) for fn in feature_names])
            except Exception:
                pass

    if not rows:
        print("  [!] No valid normal records extracted.")
        return np.array([])

    X_logs = np.array(rows, dtype=np.float32)
    print(f"  Extracted {len(X_logs):,} verified normal log entries.")
    return X_logs


def tune_contamination(X_normal: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> float:
    print("\nAuto-tuning contamination hyperparameter on Validation Set (Zero Leakage)...")
    candidates = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15]
    best_score = -float("inf")
    best_cont = 0.03
    tuning_rows = []

    for cont in candidates:
        iso = IsolationForest(
            contamination=cont,
            n_estimators=150,
            max_samples="auto",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        iso.fit(X_normal)

        raw_pred = iso.predict(X_val)
        y_pred = (raw_pred == -1).astype(int)

        prec = precision_score(y_val, y_pred, zero_division=0)
        rec = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        cm = confusion_matrix(y_val, y_pred)
        tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
        fpr = fp / max(fp + tn, 1)

        # Optimization objective: Maximize F1 while heavily penalizing False Positives (FPR)
        score = f1 - (fpr * 0.75)

        tuning_rows.append({
            "contamination": cont,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "fpr": round(fpr, 4),
            "score": round(score, 4),
        })

        print(f"  Contamination={cont:.2f} | Prec={prec:.4f} | Rec={rec:.4f} | F1={f1:.4f} | FPR={fpr:.4f} | Score={score:.4f}"
              + (" <-- Current Best" if score > best_score else ""))

        if score > best_score:
            best_score = score
            best_cont = cont

    print(f"Optimal Contamination Selected: {best_cont} (Score: {best_score:.4f})")
    pd.DataFrame(tuning_rows).to_csv(os.path.join(REPORTS_DIR, "isolation_forest_tuning.csv"), index=False)
    return best_cont


def train_isolation_forest(X_normal: np.ndarray, contamination: float = 0.03) -> tuple:
    print(f"\nTraining Isolation Forest (Contamination={contamination}, Estimators=250)...")
    t0 = time.time()
    iso = IsolationForest(
        contamination=contamination,
        n_estimators=250,
        max_samples="auto",
        max_features=1.0,
        bootstrap=False,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    iso.fit(X_normal)
    elapsed = time.time() - t0
    print(f"  Training completed in {elapsed:.2f}s")
    return iso, elapsed


def evaluate_isolation_forest(iso: IsolationForest, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    print("\nEvaluating Isolation Forest on Unseen Test Partition...")
    raw_pred = iso.predict(X_test)
    y_pred = (raw_pred == -1).astype(int)

    # Invert decision function: higher value = more anomalous
    scores = iso.score_samples(X_test)
    y_scores = 1.0 - ((scores - scores.min()) / (scores.max() - scores.min() + 1e-9))

    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_scores)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)

    print(f"  Acc={acc:.4f} | Prec={prec:.4f} | Rec={rec:.4f} | F1={f1:.4f} | AUC={auc:.4f} | FPR={fpr:.4f} | FNR={fnr:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Anomalous"], zero_division=0))

    return {
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
        "auc": auc, "fpr": fpr, "fnr": fnr,
        "confusion_matrix": cm.tolist(),
        "y_pred": y_pred, "y_scores": y_scores,
    }


def plot_anomaly_score_distribution(y_scores: np.ndarray, y_test: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.suptitle("Isolation Forest Anomaly Score Distribution (Test Set)", fontsize=11, fontweight="bold")

    normal_scores = y_scores[y_test == 0]
    attack_scores = y_scores[y_test == 1]

    ax.hist(normal_scores, bins=60, alpha=0.65, density=True, color=ACADEMIC_COLORS["normal"],
            label=f"Normal Traffic (n={len(normal_scores):,})", edgecolor=ACADEMIC_COLORS["bar_edge"], linewidth=0.5)
    ax.hist(attack_scores, bins=60, alpha=0.65, density=True, color=ACADEMIC_COLORS["anomalous"],
            label=f"Anomalous Traffic (n={len(attack_scores):,})", edgecolor=ACADEMIC_COLORS["bar_edge"], linewidth=0.5)

    ax.axvline(0.5, color=ACADEMIC_COLORS["text"], linestyle="--", linewidth=1.2, label="Decision Boundary (0.50)")
    ax.set_xlabel("Anomaly Score (Higher = More Anomalous)")
    ax.set_ylabel("Probability Density")
    ax.legend(frameon=True, edgecolor=ACADEMIC_COLORS["grid"], fontsize=8.5)
    ax.grid(axis="y")
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "16_isolation_forest_scores.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_isolation_forest_roc(y_test: np.ndarray, y_scores: np.ndarray) -> None:
    fpr_arr, tpr_arr, _ = roc_curve(y_test, y_scores)
    auc_val = roc_auc_score(y_test, y_scores)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    fig.suptitle("Isolation Forest Receiver Operating Characteristic (ROC)", fontsize=11, fontweight="bold")
    ax.plot(fpr_arr, tpr_arr, color=ACADEMIC_COLORS["iforest"], linewidth=2.0, label=f"Isolation Forest (AUC={auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6, label="Random Guess")
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.legend(frameon=True, edgecolor=ACADEMIC_COLORS["grid"], fontsize=8.5)
    ax.grid(True)
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "17_isolation_forest_roc.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_confusion_matrix_figure(cm_data: list) -> None:
    cm = np.array(cm_data)
    fig, ax = plt.subplots(figsize=(4.5, 4.2))
    fig.suptitle("Isolation Forest Confusion Matrix", fontsize=11, fontweight="bold")
    ax.imshow(cm, cmap=plt.cm.Purples, interpolation="nearest")
    class_names = ["Normal", "Anomalous"]
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(class_names, fontsize=8.5)
    ax.set_yticklabels(class_names, fontsize=8.5)
    ax.set_ylabel("True Label", fontsize=9)
    ax.set_xlabel("Predicted Label", fontsize=9)
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=10,
                    fontweight="bold", color="white" if cm[i, j] > thresh else "#212529")
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "18_isolation_forest_cm.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_combined_comparison(iso_metrics: dict) -> None:
    binary_results_path = os.path.join(TRAINING_REPORTS_DIR, "model_results.json")
    if not os.path.exists(binary_results_path):
        return

    with open(binary_results_path) as f:
        binary_results = json.load(f)

    best_name = max(binary_results, key=lambda k: binary_results[k]["test"].get("f1", 0))
    best_res = binary_results[best_name]["test"]

    metrics = ["precision", "recall", "f1", "fpr"]
    labels = ["Precision", "Recall", "F1-Score", "FPR\n(Lower=Better)"]

    sup_vals = [best_res.get(m, 0) for m in metrics]
    iso_vals = [iso_metrics.get(m, 0) for m in metrics]

    x = np.arange(len(metrics))
    w = 0.35

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    fig.suptitle(f"Supervised ({best_name.replace('_',' ').title()}) vs Unsupervised Isolation Forest", fontsize=11, fontweight="bold")

    ax.bar(x - w / 2, sup_vals, w, label=f"Supervised ({best_name.replace('_',' ').title()})",
           color=ACADEMIC_COLORS["supervised"], edgecolor=ACADEMIC_COLORS["bar_edge"], linewidth=0.8, alpha=0.9)
    ax.bar(x + w / 2, iso_vals, w, label="Isolation Forest (Unsupervised)",
           color=ACADEMIC_COLORS["iforest"], edgecolor=ACADEMIC_COLORS["bar_edge"], linewidth=0.8, alpha=0.9)

    for i in range(len(metrics)):
        ax.text(x[i] - w / 2, sup_vals[i] + 0.01, f"{sup_vals[i]:.3f}", ha="center", va="bottom", fontsize=8)
        ax.text(x[i] + w / 2, iso_vals[i] + 0.01, f"{iso_vals[i]:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Metric Score")
    ax.legend(frameon=True, edgecolor=ACADEMIC_COLORS["grid"], fontsize=8.5)
    ax.grid(axis="y")
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "19_supervised_vs_isolation.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def retrain_on_new_traffic(log_path: str) -> None:
    print(f"Retraining Isolation Forest with live traffic logs: {log_path}")
    orig_norm_path = os.path.join(MODELS_DIR, "X_normal_only.npy")
    X_normal_orig = np.load(orig_norm_path)
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))

    X_new = load_logs_as_normal(log_path, scaler, feature_names)
    if len(X_new) == 0:
        print("  [!] No new records found. Skipping retrain.")
        return

    X_combined = np.vstack([X_normal_orig, X_new])
    print(f"  Baseline rows: {len(X_normal_orig):,} | New log rows: {len(X_new):,} | Total: {len(X_combined):,}")

    existing_path = os.path.join(MODELS_DIR, "isolation_forest.pkl")
    contamination = 0.03
    if os.path.exists(existing_path):
        try:
            loaded_pipe = joblib.load(existing_path)
            contamination = getattr(loaded_pipe.named_steps["model"], "contamination", 0.03)
        except Exception:
            pass

    new_iso, _ = train_isolation_forest(X_combined, contamination)
    pipeline = Pipeline([("scaler", scaler), ("model", new_iso)])
    joblib.dump(pipeline, existing_path, compress=3)
    np.save(orig_norm_path, X_combined)
    print(f"[✓] Successfully retrained and saved compressed model -> {existing_path}")


def run_isolation_forest_training(contamination: float = None, retrain_log_path: str = None) -> None:
    if retrain_log_path:
        retrain_on_new_traffic(retrain_log_path)
        return

    X_normal, X_val, y_val, X_test, y_test, scaler, _ = load_training_data()

    if contamination is None:
        contamination = tune_contamination(X_normal, X_val, y_val)
    else:
        print(f"Using explicitly specified contamination: {contamination}")

    iso_model, train_time = train_isolation_forest(X_normal, contamination)
    metrics = evaluate_isolation_forest(iso_model, X_test, y_test)

    print("\nGenerating Evaluation Figures...")
    plot_anomaly_score_distribution(metrics["y_scores"], y_test)
    plot_isolation_forest_roc(y_test, metrics["y_scores"])
    plot_confusion_matrix_figure(metrics["confusion_matrix"])
    plot_combined_comparison(metrics)

    # Save as full production pipeline with scaler
    pipeline = Pipeline([("scaler", scaler), ("model", iso_model)])
    model_path = os.path.join(MODELS_DIR, "isolation_forest.pkl")
    joblib.dump(pipeline, model_path, compress=3)
    print(f"\n[✓] Saved compressed Isolation Forest pipeline -> {model_path}")

    metrics_to_save = {k: v for k, v in metrics.items() if k not in ("y_pred", "y_scores")}
    metrics_to_save["contamination"] = contamination
    metrics_to_save["train_time_s"] = round(train_time, 2)
    with open(os.path.join(REPORTS_DIR, "isolation_forest_metrics.json"), "w") as f:
        json.dump(metrics_to_save, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AIWAF Phase 5 - Isolation Forest Anomaly Detection")
    parser.add_argument("--contamination", type=float, default=None, help="Contamination parameter (0.01-0.20)")
    parser.add_argument("--retrain-on-logs", default=None, metavar="LOG_PATH", help="Path to JSONL traffic log for continuous learning")
    args = parser.parse_args()

    run_isolation_forest_training(contamination=args.contamination, retrain_log_path=args.retrain_on_logs)