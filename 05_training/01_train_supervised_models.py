"""
AIWAF - Supervised Model Training & Evaluation Engine

Trains and benchmarks candidate machine learning classifiers for Layer-7 threat detection:
1. Loads preprocessed partitions from models/.
2. Trains Set A (Binary: Normal vs Anomalous) and Set B (Multi-class attack categories).
3. Algorithms: Logistic Regression, Random Forest, XGBoost, MLP Neural Network (and optional SVM).
4. Evaluates performance across Accuracy, Precision, Recall, F1-Score, ROC-AUC, FPR, and FNR.
5. Exports production pipelines (packaging the fitted StandardScaler) and academic figures.
"""

import argparse
import importlib
import json
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve,
)
from sklearn.utils.class_weight import compute_class_weight

# resolve project root paths dynamically
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("XGBoost not installed. Run: pip install xgboost")

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
REPORTS_DIR = SCRIPT_DIR
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

RANDOM_STATE = 42

# academic plotting theme
ACADEMIC_COLORS = {
    "logistic_regression": "#1864ab",
    "random_forest": "#2b8a3e",
    "xgboost": "#e67700",
    "svm": "#7048e8",
    "neural_network": "#c92a2a",
    "text": "#212529",
    "grid": "#dee2e6",
    "bar_edge": "#343a40"
}

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#495057",
    "axes.linewidth": 0.9,
    "axes.labelcolor": ACADEMIC_COLORS["text"],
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


def load_splits() -> dict:
    print("Loading preprocessed training and evaluation splits...")
    required = [
        "X_train.npy", "X_val.npy", "X_test.npy",
        "y_train.npy", "y_val.npy", "y_test.npy",
        "scaler.pkl", "label_encoder.pkl", "feature_names.pkl",
    ]
    for f in required:
        p = os.path.join(MODELS_DIR, f)
        if not os.path.exists(p):
            sys.exit(f"Missing required artifact: {p}\nRun 04_preprocessing/01_preprocess_hybrid_dataset.py first.")

    data = {
        "X_train": np.load(os.path.join(MODELS_DIR, "X_train.npy")),
        "X_val": np.load(os.path.join(MODELS_DIR, "X_val.npy")),
        "X_test": np.load(os.path.join(MODELS_DIR, "X_test.npy")),
        "y_train": np.load(os.path.join(MODELS_DIR, "y_train.npy")),
        "y_val": np.load(os.path.join(MODELS_DIR, "y_val.npy")),
        "y_test": np.load(os.path.join(MODELS_DIR, "y_test.npy")),
        "scaler": joblib.load(os.path.join(MODELS_DIR, "scaler.pkl")),
        "label_encoder": joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl")),
        "feature_names": joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl")),
    }

    # load multi-class arrays if available
    for arr in ["ym_train", "ym_val", "ym_test"]:
        p = os.path.join(MODELS_DIR, f"{arr}.npy")
        data[arr] = np.load(p) if os.path.exists(p) else None

    for pkl in ["attack_type_map.pkl", "int_to_attack_type.pkl"]:
        p = os.path.join(MODELS_DIR, pkl)
        data[pkl.replace(".pkl", "")] = joblib.load(p) if os.path.exists(p) else None

    classes = np.unique(data["y_train"])
    weights = compute_class_weight("balanced", classes=classes, y=data["y_train"])
    data["class_weights"] = {int(c): float(w) for c, w in zip(classes, weights)}

    if data["ym_train"] is not None:
        classes_m = np.unique(data["ym_train"])
        weights_m = compute_class_weight("balanced", classes=classes_m, y=data["ym_train"])
        data["multiclass_weights"] = {int(c): float(w) for c, w in zip(classes_m, weights_m)}
    else:
        data["multiclass_weights"] = data["class_weights"]

    counts = np.bincount(data["y_train"].astype(int))
    print(f"Partitions loaded -> Train: {len(data['y_train']):,} | Val: {len(data['y_val']):,} | Test: {len(data['y_test']):,}")
    print(f"Class distribution in training -> Normal: {counts[0]:,} | Anomalous: {counts[1]:,}\n")
    return data


def build_models(cw: dict, y_train: np.ndarray,
                 multiclass: bool = False,
                 n_classes: int = 2,
                 skip_svm: bool = True) -> dict:
    models = {}

    # 1. Logistic Regression
    models["logistic_regression"] = LogisticRegression(
        C=1.0, penalty="l2", solver="lbfgs", max_iter=1000,
        class_weight=cw if not multiclass else "balanced",
        n_jobs=-1, random_state=RANDOM_STATE,
    )

    # 2. Random Forest
    models["random_forest"] = RandomForestClassifier(
        n_estimators=300, max_depth=None,
        min_samples_split=5, min_samples_leaf=2,
        max_features="sqrt",
        class_weight=cw if not multiclass else "balanced",
        n_jobs=-1, random_state=RANDOM_STATE,
    )

    # 3. XGBoost
    if XGB_AVAILABLE:
        if multiclass:
            models["xgboost"] = xgb.XGBClassifier(
                n_estimators=400, max_depth=6,
                learning_rate=0.1, subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=5, gamma=0.1,
                objective="multi:softprob",
                num_class=n_classes,
                eval_metric="mlogloss",
                tree_method="hist",
                random_state=RANDOM_STATE, verbosity=0,
            )
        else:
            counts = np.bincount(y_train.astype(int))
            ratio = counts[0] / max(counts[1], 1)
            spw = ratio if ratio > 1.5 else 1.0
            models["xgboost"] = xgb.XGBClassifier(
                n_estimators=400, max_depth=6,
                learning_rate=0.1, subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=5, gamma=0.1,
                scale_pos_weight=spw,
                eval_metric="logloss",
                tree_method="hist",
                random_state=RANDOM_STATE, verbosity=0,
            )

    # 4. Support Vector Classifier (Optional)
    if not skip_svm:
        models["svm"] = SVC(
            kernel="rbf", C=10.0, gamma="scale",
            probability=True,
            class_weight=cw if not multiclass else "balanced",
            random_state=RANDOM_STATE, cache_size=1000,
        )

    # 5. MLP Neural Network
    models["neural_network"] = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation="relu", solver="adam",
        alpha=1e-4, batch_size=256,
        learning_rate="adaptive",
        learning_rate_init=1e-3,
        max_iter=200, early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=RANDOM_STATE,
    )

    return models


def evaluate_binary(model, X, y, le, split="Test") -> dict:
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None

    acc = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred, zero_division=0)
    rec = recall_score(y, y_pred, zero_division=0)
    f1 = f1_score(y, y_pred, zero_division=0)
    auc = roc_auc_score(y, y_prob) if y_prob is not None else float("nan")
    cm = confusion_matrix(y, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)

    print(f"  [{split}] Acc={acc:.4f} | Prec={prec:.4f} | Rec={rec:.4f} | F1={f1:.4f} | AUC={auc:.4f} | FPR={fpr:.4f}")
    return {
        "accuracy": acc, "precision": prec,
        "recall": rec, "f1": f1,
        "auc": auc, "fpr": fpr, "fnr": fnr,
        "confusion_matrix": cm.tolist(),
        "y_prob": y_prob, "y_pred": y_pred,
    }


def evaluate_multiclass(model, X, y_multi, int_to_attack, split="Test") -> dict:
    y_pred = model.predict(X)
    labels = sorted(int_to_attack.keys())
    names = [int_to_attack[l] for l in labels]
    acc = accuracy_score(y_multi, y_pred)
    macro_f1 = f1_score(y_multi, y_pred, average="macro", zero_division=0)

    print(f"  [{split}] Multi-class -> Acc={acc:.4f} | Macro-F1={macro_f1:.4f}")

    per_class = f1_score(y_multi, y_pred, labels=labels, average=None, zero_division=0)
    per_class_dict = {names[i]: round(float(per_class[i]), 4) for i in range(len(names))}
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_f1": per_class_dict,
        "confusion_matrix": confusion_matrix(y_multi, y_pred).tolist(),
    }


def plot_confusion_matrices(results, le):
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.0))
    fig.suptitle("Binary Classification Confusion Matrices (Test Set)", fontsize=12, fontweight="bold", y=1.03)
    if n == 1:
        axes = [axes]
    class_names = le.classes_
    for ax, (name, res) in zip(axes, results.items()):
        cm = np.array(res["test"]["confusion_matrix"])
        im = ax.imshow(cm, cmap=plt.cm.Blues, interpolation="nearest")
        ax.set_title(name.replace("_", " ").title(), fontsize=10, fontweight="bold")
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, fontsize=8)
        ax.set_yticklabels(class_names, fontsize=8)
        ax.set_ylabel("True Label", fontsize=9)
        ax.set_xlabel("Predicted Label", fontsize=9)
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=9,
                        fontweight="bold", color="white" if cm[i, j] > thresh else "#212529")
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "10_confusion_matrices.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_roc_curves(results):
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.suptitle("Receiver Operating Characteristic (ROC) Comparison", fontsize=11, fontweight="bold")
    for name, res in results.items():
        y_prob = res["test"].get("y_prob")
        if y_prob is None:
            continue
        fpr_a, tpr_a, _ = roc_curve(res["y_test"], y_prob)
        auc_val = res["test"]["auc"]
        color = ACADEMIC_COLORS.get(name, "#343a40")
        ax.plot(fpr_a, tpr_a, color=color, linewidth=1.8, label=f"{name.replace('_', ' ').title()} (AUC={auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6, label="Random Guess")
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.legend(frameon=True, edgecolor=ACADEMIC_COLORS["grid"], fontsize=8.5)
    ax.grid(True)
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "11_roc_curves.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_metric_comparison(results):
    metrics = ["accuracy", "precision", "recall", "f1", "auc"]
    model_names = list(results.keys())
    x = np.arange(len(metrics))
    width = 0.8 / len(model_names)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    fig.suptitle("Model Evaluation Metrics on Test Set", fontsize=11, fontweight="bold")
    for i, (name, res) in enumerate(results.items()):
        vals = [res["test"].get(m, 0) for m in metrics]
        color = ACADEMIC_COLORS.get(name, "#495057")
        bars = ax.bar(x + i * width, vals, width, label=name.replace("_", " ").title(),
                      color=color, edgecolor=ACADEMIC_COLORS["bar_edge"], linewidth=0.8, alpha=0.9)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=6.5, rotation=45)
    ax.set_xticks(x + width * (len(model_names) - 1) / 2)
    ax.set_xticklabels([m.upper() if m in ("f1", "auc") else m.title() for m in metrics])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Metric Score")
    ax.legend(frameon=True, edgecolor=ACADEMIC_COLORS["grid"], fontsize=8.5)
    ax.grid(axis="y")
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "12_metric_comparison.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_per_attack_f1(mc_results):
    if not mc_results:
        return
    all_attacks = set()
    for res in mc_results.values():
        all_attacks.update(res["test"]["per_class_f1"].keys())
    all_attacks = sorted(all_attacks - {"normal"})
    model_names = list(mc_results.keys())
    heat = np.zeros((len(model_names), len(all_attacks)))
    for i, (mname, res) in enumerate(mc_results.items()):
        for j, attack in enumerate(all_attacks):
            heat[i, j] = res["test"]["per_class_f1"].get(attack, 0)
    fig, ax = plt.subplots(figsize=(11, max(3.5, len(model_names) * 1.2)))
    fig.suptitle("Per-Attack Type F1-Score Breakdown (Test Set)", fontsize=11, fontweight="bold")
    im = ax.imshow(heat, cmap="YlGn", vmin=0, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, label="F1 Score")
    ax.set_xticks(range(len(all_attacks)))
    ax.set_xticklabels([a.replace("_", "\n") for a in all_attacks], fontsize=8)
    ax.set_yticks(range(len(model_names)))
    ax.set_yticklabels([m.replace("_", " ").title() for m in model_names], fontsize=8.5)
    for i in range(len(model_names)):
        for j in range(len(all_attacks)):
            ax.text(j, i, f"{heat[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    fontweight="bold", color="white" if heat[i, j] > 0.6 else "#212529")
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "15_per_attack_f1.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_feature_importance(model, feature_names, model_name):
    if not hasattr(model, "feature_importances_"):
        return
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:15]
    top_names = [feature_names[i] for i in indices]
    top_vals = importances[indices]
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.suptitle(f"Top 15 Feature Importances ({model_name.replace('_', ' ').title()})", fontsize=11, fontweight="bold")
    ax.barh(range(len(top_names)), top_vals[::-1],
            color=ACADEMIC_COLORS.get(model_name, "#1864ab"),
            edgecolor=ACADEMIC_COLORS["bar_edge"], linewidth=0.8, alpha=0.9)
    ax.set_yticks(range(len(top_names)))
    ax.set_yticklabels([n.replace("_", " ") for n in top_names[::-1]], fontsize=8)
    ax.set_xlabel("Relative Importance")
    ax.grid(axis="x")
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, f"13_feature_importance_{model_name}.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def train_model_set(models, X_tr, X_vl, X_ts,
                    y_tr, y_vl, y_ts,
                    le, f_names, scaler,
                    label="binary",
                    int_to_attack=None) -> dict:
    is_mc = (label == "multiclass")
    results = {}
    print(f"Training {label.upper()} Classifiers...")

    for model_name, model in models.items():
        print(f"\nEvaluating [{label.upper()}] -> {model_name.replace('_', ' ').upper()}")
        t0 = time.time()
        model.fit(X_tr, y_tr)
        train_time = time.time() - t0
        print(f"  Training completed in {train_time:.1f}s")

        if is_mc:
            val_m = evaluate_multiclass(model, X_vl, y_vl, int_to_attack, "Validation")
            test_m = evaluate_multiclass(model, X_ts, y_ts, int_to_attack, "Test")
        else:
            val_m = evaluate_binary(model, X_vl, y_vl, le, "Validation")
            test_m = evaluate_binary(model, X_ts, y_ts, le, "Test")
            test_m["y_test"] = y_ts

        results[model_name] = {
            "model": model,
            "train_time_s": round(train_time, 2),
            "val": val_m,
            "test": test_m,
            "y_test": y_ts,
        }

        # save complete pipeline packaging the fitted scaler
        pipeline = Pipeline([("scaler", scaler), ("model", model)])
        model_path = os.path.join(MODELS_DIR, f"{label}_{model_name}.pkl")
        joblib.dump(pipeline, model_path)
        print(f"  Saved deployment pipeline -> {model_path}")

        if not is_mc:
            plot_feature_importance(model, f_names, model_name)

    return results


def print_and_save_summary(binary_results, mc_results):
    metrics = ["accuracy", "precision", "recall", "f1", "auc", "fpr", "fnr"]
    rows = []
    for name, res in binary_results.items():
        row = {"model": name, "train_time_s": res["train_time_s"]}
        row.update({m: round(res["test"].get(m, float("nan")), 4) for m in metrics})
        rows.append(row)
    summary = pd.DataFrame(rows).set_index("model")

    print("\nSummary of Binary Classifiers (Test Set):")
    print(summary.to_string())
    summary.to_csv(os.path.join(REPORTS_DIR, "model_comparison.csv"))

    if mc_results:
        mc_rows = []
        for name, res in mc_results.items():
            mc_rows.append({
                "model": name,
                "accuracy": round(res["test"]["accuracy"], 4),
                "macro_f1": round(res["test"]["macro_f1"], 4),
                "train_time": res["train_time_s"],
            })
        mc_summary = pd.DataFrame(mc_rows).set_index("model")
        print("\nSummary of Multi-Class Attack Classifiers (Test Set):")
        print(mc_summary.to_string())
        mc_summary.to_csv(os.path.join(REPORTS_DIR, "multiclass_comparison.csv"))

    # save JSON configuration for middleware integration
    json_out = {}
    for name, res in binary_results.items():
        json_out[name] = {
            "train_time_s": res["train_time_s"],
            "validation": {k: v for k, v in res["val"].items() if k not in ("y_prob", "y_pred", "confusion_matrix", "y_test")},
            "test": {k: v for k, v in res["test"].items() if k not in ("y_prob", "y_pred", "y_test", "confusion_matrix")},
        }
    with open(os.path.join(REPORTS_DIR, "model_results.json"), "w") as f:
        json.dump(json_out, f, indent=2)

    return summary


def save_best_model(summary):
    best = summary["f1"].idxmax()
    best_path = os.path.join(MODELS_DIR, "best_model_name.txt")
    with open(best_path, "w") as f:
        f.write(f"binary_{best}")
    print(f"\nTop-Performing Model by F1-Score: {best.upper()} (F1: {summary.loc[best, 'f1']:.4f})")
    print(f"Registered as production default in: {best_path}")


def run_training(skip_multiclass=False, skip_svm=True) -> dict:
    data = load_splits()

    X_tr = data["X_train"]
    X_vl = data["X_val"]
    X_ts = data["X_test"]
    y_tr = data["y_train"]
    y_vl = data["y_val"]
    y_ts = data["y_test"]
    le = data["label_encoder"]
    cw = data["class_weights"]
    fn = data["feature_names"]
    sc = data["scaler"]
    i2a = data.get("int_to_attack_type")
    ym_tr = data.get("ym_train")
    ym_vl = data.get("ym_val")
    ym_ts = data.get("ym_test")
    mcw = data.get("multiclass_weights", cw)

    # train binary models
    binary_models = build_models(cw, y_tr, multiclass=False, skip_svm=skip_svm)
    binary_results = train_model_set(binary_models, X_tr, X_vl, X_ts, y_tr, y_vl, y_ts, le, fn, sc, label="binary")

    # train multi-class models
    mc_results = {}
    if not skip_multiclass and ym_tr is not None and i2a is not None:
        n_classes = len(np.unique(ym_tr))
        mc_models = build_models(mcw, ym_tr, multiclass=True, n_classes=n_classes, skip_svm=skip_svm)
        mc_results = train_model_set(mc_models, X_tr, X_vl, X_ts, ym_tr, ym_vl, ym_ts, le, fn, sc, label="multiclass", int_to_attack=i2a)

    # generate analysis reports
    print("\nGenerating model evaluation plots...")
    plot_confusion_matrices(binary_results, le)
    plot_roc_curves(binary_results)
    plot_metric_comparison(binary_results)
    if mc_results:
        plot_per_attack_f1(mc_results)

    summary = print_and_save_summary(binary_results, mc_results)
    save_best_model(summary)

    print("\nModel training and validation pipeline completed successfully.")
    return {"binary": binary_results, "multiclass": mc_results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AIWAF Phase 4 - Supervised Model Training")
    parser.add_argument("--skip-svm", action="store_true", default=True, help="Skip SVM to avoid long training times on large datasets (default: True)")
    parser.add_argument("--include-svm", dest="skip_svm", action="store_false", help="Include SVM in training")
    parser.add_argument("--skip-multiclass", action="store_true", help="Train binary models only")
    args = parser.parse_args()

    run_training(skip_multiclass=args.skip_multiclass, skip_svm=args.skip_svm)