"""
AIWAF - Dataset Preprocessing & Partitioning Pipeline

This script prepares the hybrid HTTP dataset for model training and evaluation:
1. Loads and deduplicates HTTP records.
2. Extracts 75 numerical features per request using the feature engineering engine.
3. Performs source- and class-stratified splits (Train: 70%, Val: 10%, Test: 20%).
4. Cleans and clips outlier values using statistics calculated only on the training set (preventing data leakage).
5. Fits a StandardScaler on the training split and scales all partitions.
6. Applies SMOTE oversampling to the scaled training data to handle class imbalance.
7. Saves all processed arrays (.npy) and serialization artifacts (.pkl) to models/.
"""

import argparse
import importlib
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

# resolve project root paths dynamically
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# dynamic imports for modules inside numeric folder names
eda_module = importlib.import_module("02_eda.01_eda_hybrid_dataset")
feat_module = importlib.import_module("03_features.01_feature_engineering")

load_data = eda_module.load_data
extract_features_from_dataframe = feat_module.extract_features_from_dataframe

# optional imbalanced-learn import
try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False
    print("imbalanced-learn not found. SMOTE will be skipped (pip install imbalanced-learn).")

# output directories
OUTPUT_MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
OUTPUT_REPORTS_DIR = SCRIPT_DIR
os.makedirs(OUTPUT_MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUT_REPORTS_DIR, exist_ok=True)

DEFAULT_DATASET = os.path.join(PROJECT_ROOT, "01_datasets", "hybrid_dataset.csv")

RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE = 0.10

# plot styling
ACADEMIC_COLORS = {
    "normal": "#2b8a3e",
    "anomalous": "#c92a2a",
    "primary": "#1864ab",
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

ATTACK_TYPE_PATTERNS = {
    "sqli": r"union.{0,20}select|select.{0,30}from|drop\s+table|sleep\s*\(|waitfor|or\s+'1'|insert\s+into|1=1",
    "xss": r"<script|onerror\s*=|javascript:|alert\s*\(|document\.cookie|<iframe|<svg",
    "path_traversal": r"\.\./|etc/passwd|etc/shadow|windows.system32",
    "cmdi": r";\s*(cat|wget|curl|bash|sh)\s|/etc/passwd|/bin/|`[^`]+`|\$\([^)]+\)",
    "ssrf": r"169\.254\.169\.254|metadata\.google|file://|dict://|gopher://",
    "log4shell": r"\$\{jndi:",
    "xxe": r"<!DOCTYPE|<!ENTITY|SYSTEM\s+['\"]",
    "jwt_abuse": r"alg.*none|kid.*\.\.|eyJ.*forged",
    "graphql_abuse": r"__schema|__type|introspection",
    "rest_abuse": r"role.*admin|is_admin.*true|TRACE|CONNECT",
    "csrf": r"csrf_token=&|csrf_token=invalid",
}

ATTACK_TYPE_TO_INT = {
    "normal": 0, "sqli": 1, "xss": 2, "path_traversal": 3, "cmdi": 4,
    "ssrf": 5, "log4shell": 6, "xxe": 7, "jwt_abuse": 8, "graphql_abuse": 9,
    "rest_abuse": 10, "csrf": 11, "unknown_attack": 12,
}
INT_TO_ATTACK_TYPE = {v: k for k, v in ATTACK_TYPE_TO_INT.items()}


def encode_binary_labels(series: pd.Series):
    le = LabelEncoder()
    le.classes_ = np.array(["normal", "anomalous"])
    y = (series.astype(str).str.lower().str.strip()
         .map({"normal": 0, "anomalous": 1}).values)
    return y.astype(float), le


def infer_attack_type(row: pd.Series) -> str:
    if str(row.get("classification", "")).lower() == "normal":
        return "normal"

    combined = (str(row.get("url", "")) + " " + str(row.get("content", ""))).lower()

    for attack_type, pattern in ATTACK_TYPE_PATTERNS.items():
        if pd.Series([combined]).str.contains(pattern, case=False, regex=True).iloc[0]:
            return attack_type

    if "attack_type" in row.index:
        at = str(row["attack_type"]).lower().strip()
        if at in ATTACK_TYPE_TO_INT:
            return at

    return "unknown_attack"


def encode_multiclass_labels(df: pd.DataFrame) -> np.ndarray:
    print("Inferring multi-class attack labels...")
    labels = df.apply(infer_attack_type, axis=1)
    dist = labels.value_counts()
    print("Attack type distribution:")
    for attack, cnt in dist.items():
        print(f"  {attack:18s}: {cnt:6,} ({cnt / len(df) * 100:5.2f}%)")
    return labels.map(ATTACK_TYPE_TO_INT).fillna(12).astype(int).values


def source_stratified_split(X, y_bin, y_multi, source_col):
    print("Executing source-stratified train/validation/test split...")
    source_int = (source_col == "synthetic").astype(int).values
    strat_key = y_bin * 10 + source_int

    X_tv, X_ts, yb_tv, yb_ts, ym_tv, ym_ts, src_tv, src_ts = train_test_split(
        X, y_bin, y_multi, source_int,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=strat_key
    )

    val_ratio = VAL_SIZE / (1 - TEST_SIZE)
    strat_tv = yb_tv * 10 + src_tv

    X_tr, X_vl, yb_tr, yb_vl, ym_tr, ym_vl = train_test_split(
        X_tv, yb_tv, ym_tv,
        test_size=val_ratio,
        random_state=RANDOM_STATE,
        stratify=strat_tv
    )

    print(f"Train split: {len(yb_tr):,} | Val split: {len(yb_vl):,} | Test split: {len(yb_ts):,}")
    print(f"Test partition composition -> CSIC: {(src_ts == 0).sum():,} | Synthetic: {(src_ts == 1).sum():,}")
    return X_tr, X_vl, X_ts, yb_tr, yb_vl, yb_ts, ym_tr, ym_vl, ym_ts


def clean_and_clip_partitions(X_tr_df: pd.DataFrame, X_vl_df: pd.DataFrame, X_ts_df: pd.DataFrame):
    """
    Fits imputation and outlier clipping rules strictly on the training partition
    to prevent data leakage into validation and test sets.
    """
    print("Cleaning feature matrices (fitting bounds on training set only)...")
    
    # replace infinities
    X_tr_clean = X_tr_df.replace([np.inf, -np.inf], np.nan)
    X_vl_clean = X_vl_df.replace([np.inf, -np.inf], np.nan)
    X_ts_clean = X_ts_df.replace([np.inf, -np.inf], np.nan)

    # compute medians from train only
    train_medians = X_tr_clean.median().fillna(0)
    X_tr_clean = X_tr_clean.fillna(train_medians)
    X_vl_clean = X_vl_clean.fillna(train_medians)
    X_ts_clean = X_ts_clean.fillna(train_medians)

    # compute quantile bounds from train only
    for col in X_tr_clean.select_dtypes(include=[np.number]).columns:
        lo = X_tr_clean[col].quantile(0.001)
        hi = X_tr_clean[col].quantile(0.999)
        if hi > lo:
            X_tr_clean[col] = X_tr_clean[col].clip(lo, hi)
            X_vl_clean[col] = X_vl_clean[col].clip(lo, hi)
            X_ts_clean[col] = X_ts_clean[col].clip(lo, hi)

    return X_tr_clean.values.astype(np.float32), X_vl_clean.values.astype(np.float32), X_ts_clean.values.astype(np.float32)


def apply_scaled_smote(X_tr_scaled: np.ndarray, y_tr: np.ndarray, ym_tr: np.ndarray):
    """
    Applies SMOTE on the normalized/scaled feature space so Euclidean distances
    are calculated on an even, zero-mean unit-variance metric.
    """
    if not SMOTE_AVAILABLE:
        print("SMOTE skipped: balanced class weights will be used during training.")
        return X_tr_scaled, y_tr, ym_tr

    unique, counts = np.unique(ym_tr, return_counts=True)
    min_count = counts.min()
    max_count = counts.max()
    k = max(1, min(5, min_count - 1))

    sampling_strategy = {}
    cap = min(max_count, 10_000)
    for cls, cnt in zip(unique, counts):
        if cnt < 6:
            # skip rare classes with fewer samples than neighbors
            sampling_strategy[int(cls)] = int(cnt)
        elif cnt < cap:
            sampling_strategy[int(cls)] = min(cap, cnt * 3)
        else:
            sampling_strategy[int(cls)] = int(cnt)

    print(f"Applying SMOTE on scaled training features (cap={cap:,}, k_neighbors={k})...")
    try:
        sm = SMOTE(random_state=RANDOM_STATE, k_neighbors=k, sampling_strategy=sampling_strategy)
        X_res, ym_res = sm.fit_resample(X_tr_scaled, ym_tr)
        y_res = (ym_res > 0).astype(int)
        print(f"Resampling complete -> Samples before: {len(y_tr):,}, Samples after: {len(y_res):,}")
        return X_res, y_res, ym_res
    except Exception as e:
        print(f"SMOTE skipped ({e}). Using original training distribution.")
        return X_tr_scaled, y_tr, ym_tr


def feature_drift_report(X_df, source_col, feature_names):
    if "synthetic" not in source_col.values:
        print("Single-source dataset detected. Skipping drift report.")
        return

    print("Evaluating feature drift between CSIC 2010 and synthetic requests...")
    csic_X = X_df[source_col == "csic_2010"].values
    synth_X = X_df[source_col == "synthetic"].values
    if not len(csic_X) or not len(synth_X):
        return

    drifts = []
    for i, fname in enumerate(feature_names):
        c_mean = csic_X[:, i].mean()
        s_mean = synth_X[:, i].mean()
        pooled_std = np.sqrt((csic_X[:, i].var() + synth_X[:, i].var()) / 2 + 1e-6)
        drift = abs(c_mean - s_mean) / pooled_std
        drifts.append((fname, drift, c_mean, s_mean))

    drifts.sort(key=lambda x: x[1], reverse=True)
    top = drifts[:10]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    names = [d[0].replace("_", "\n") for d in top]
    values = [d[1] for d in top]
    colors = [ACADEMIC_COLORS["anomalous"] if v > 2.0 else ACADEMIC_COLORS["primary"] for v in values]

    ax.bar(range(len(names)), values, color=colors, edgecolor=ACADEMIC_COLORS["bar_edge"], linewidth=0.8, alpha=0.9)
    ax.axhline(2.0, color="#d9480f", linestyle="--", linewidth=1.2, label="2.0σ Drift Threshold")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("Drift (Standard Deviations)")
    ax.set_title("Top 10 Feature Drift: CSIC 2010 vs Synthetic Subsets", fontweight="bold", pad=12)
    ax.legend(frameon=True, edgecolor=ACADEMIC_COLORS["grid"])
    ax.grid(axis="y")

    plt.tight_layout()
    path = os.path.join(OUTPUT_REPORTS_DIR, "32_feature_drift.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved drift analysis figure: {path}")


def fit_scaler(X_tr, X_vl, X_ts):
    print("Fitting StandardScaler (train partition only)...")
    sc = StandardScaler()
    return sc.fit_transform(X_tr), sc.transform(X_vl), sc.transform(X_ts), sc


def get_class_weights(y):
    classes = np.unique(y)
    weights = compute_class_weight("balanced", classes=classes, y=y)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def get_multiclass_weights(ym):
    classes = np.unique(ym)
    weights = compute_class_weight("balanced", classes=classes, y=ym)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def run_preprocessing(csv_path: str) -> dict:
    print(f"\nStarting Preprocessing Pipeline\nInput Dataset: {csv_path}\n")

    df = load_data(csv_path)
    initial_len = len(df)
    df = df.drop_duplicates()
    print(f"Removed {initial_len - len(df):,} exact duplicate rows. Remaining: {len(df):,}")

    if "classification" not in df.columns:
        sys.exit("Error: 'classification' column missing.")

    is_hybrid = "source" in df.columns
    sources = df["source"].fillna("csic_2010") if is_hybrid else pd.Series(["csic_2010"] * len(df))

    # extract features
    X_df = extract_features_from_dataframe(df)
    feature_names = X_df.columns.tolist()

    # encode target labels
    y_raw, le = encode_binary_labels(df["classification"])
    valid = (y_raw == 0) | (y_raw == 1)

    X_df = X_df[valid].reset_index(drop=True)
    df = df[valid].reset_index(drop=True)
    sources = sources[valid].reset_index(drop=True)
    y_bin = y_raw[valid].astype(int)

    y_multi = encode_multiclass_labels(df)

    # generate pre-split drift diagnostics
    feature_drift_report(X_df, sources, feature_names)

    # stratified train/validation/test split
    (X_tr_df, X_vl_df, X_ts_df,
     yb_tr, yb_vl, yb_ts,
     ym_tr, ym_vl, ym_ts) = source_stratified_split(X_df, y_bin, y_multi, sources)

    # clean & clip using train statistics only (Zero Data Leakage)
    X_tr_raw, X_vl_raw, X_ts_raw = clean_and_clip_partitions(X_tr_df, X_vl_df, X_ts_df)

    # fit scaler on training partition only
    X_tr_s, X_vl_s, X_ts_s, scaler = fit_scaler(X_tr_raw, X_vl_raw, X_ts_raw)

    # apply SMOTE to scaled features
    X_tr_final, yb_tr_final, ym_tr_final = apply_scaled_smote(X_tr_s, yb_tr, ym_tr)

    # calculate class weights
    cw = get_class_weights(yb_tr_final)
    mcw = get_multiclass_weights(ym_tr_final)

    # isolate scaled normal rows for one-class anomaly models
    normal_mask = yb_tr_final == 0
    X_normal_only = X_tr_final[normal_mask]
    np.save(os.path.join(OUTPUT_MODELS_DIR, "X_normal_only.npy"), X_normal_only)

    # save preprocessing artifacts
    print(f"\nPersisting artifacts to: {OUTPUT_MODELS_DIR}/")
    joblib.dump(scaler, os.path.join(OUTPUT_MODELS_DIR, "scaler.pkl"))
    joblib.dump(le, os.path.join(OUTPUT_MODELS_DIR, "label_encoder.pkl"))
    joblib.dump(feature_names, os.path.join(OUTPUT_MODELS_DIR, "feature_names.pkl"))
    joblib.dump(ATTACK_TYPE_TO_INT, os.path.join(OUTPUT_MODELS_DIR, "attack_type_map.pkl"))
    joblib.dump(INT_TO_ATTACK_TYPE, os.path.join(OUTPUT_MODELS_DIR, "int_to_attack_type.pkl"))

    np.save(os.path.join(OUTPUT_MODELS_DIR, "X_train.npy"), X_tr_final)
    np.save(os.path.join(OUTPUT_MODELS_DIR, "X_val.npy"), X_vl_s)
    np.save(os.path.join(OUTPUT_MODELS_DIR, "X_test.npy"), X_ts_s)
    np.save(os.path.join(OUTPUT_MODELS_DIR, "y_train.npy"), yb_tr_final)
    np.save(os.path.join(OUTPUT_MODELS_DIR, "y_val.npy"), yb_vl)
    np.save(os.path.join(OUTPUT_MODELS_DIR, "y_test.npy"), yb_ts)
    np.save(os.path.join(OUTPUT_MODELS_DIR, "ym_train.npy"), ym_tr_final)
    np.save(os.path.join(OUTPUT_MODELS_DIR, "ym_val.npy"), ym_vl)
    np.save(os.path.join(OUTPUT_MODELS_DIR, "ym_test.npy"), ym_ts)

    corr_path = os.path.join(OUTPUT_REPORTS_DIR, "feature_correlation.csv")
    pd.DataFrame(X_tr_raw, columns=feature_names).corr().to_csv(corr_path)
    print(f"Saved feature correlation matrix: {corr_path}")

    print("\nPreprocessing pipeline completed successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AIWAF Phase 3 - Dataset Preprocessing")
    parser.add_argument("--data", default=DEFAULT_DATASET, help=f"Path to input CSV (default: {DEFAULT_DATASET})")
    args = parser.parse_args()
    run_preprocessing(args.data)