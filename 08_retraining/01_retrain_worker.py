"""
AIWAF - Continuous Learning & Auto-Retraining Worker

Reads production telemetry logs (logs/aiwaf_traffic.jsonl), extracts confirmed
benign traffic, updates the baseline data (models/X_normal_only.npy), retrains
unsupervised anomaly detectors (Isolation Forest & Autoencoder), and notifies
the live reverse proxy to hot-reload the new models.
"""

import argparse
import importlib.util
import json
import os
import sys
import time
import httpx
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "06_anomaly_detection")
LOG_PATH = os.path.join(LOG_DIR, "aiwaf_traffic.jsonl")


def get_feature_extractor():
    feat_path = os.path.join(PROJECT_ROOT, "03_features", "01_feature_engineering.py")
    spec = importlib.util.spec_from_file_location("feature_engineering", feat_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if hasattr(module, "RequestFeatureExtractor"):
        extractor_cls = getattr(module, "RequestFeatureExtractor")
        def _wrapper(raw_dict: dict) -> dict:
            return extractor_cls(
                url=raw_dict.get("url", ""),
                body=raw_dict.get("content", "") or raw_dict.get("body", ""),
                headers=raw_dict.get("headers", {}),
                method=raw_dict.get("method", "GET"),
            ).extract()
        return _wrapper

    if hasattr(module, "extract_features_single_request"):
        return getattr(module, "extract_features_single_request")

    raise AttributeError("Could not load feature extraction function.")

extract_features_single_request = get_feature_extractor()


def load_new_normal_samples(feature_names: list, min_samples: int = 10) -> np.ndarray:
    if not os.path.exists(LOG_PATH):
        print("  [!] No traffic log found.")
        return np.array([])

    normal_entries = []
    with open(LOG_PATH, "r", encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line.strip())
                # Only collect verified safe traffic
                if not entry.get("is_malicious", True) and entry.get("blocked_by") == "allowed":
                    normal_entries.append(entry)
            except Exception:
                pass

    if len(normal_entries) < min_samples:
        print(f"  [i] Only {len(normal_entries)} new normal samples found (minimum required: {min_samples}). Skipping.")
        return np.array([])

    print(f"  [✓] Found {len(normal_entries):,} confirmed benign requests for retraining.")
    rows = []
    for item in normal_entries:
        try:
            raw_dict = {
                "method": item.get("method", "GET"),
                "url": item.get("url", ""),
                "content": "",
                "headers": {},
            }
            feats = extract_features_single_request(raw_dict)
            rows.append([feats.get(fn, 0.0) for fn in feature_names])
        except Exception:
            pass

    return np.array(rows, dtype=np.float32)


def retrain_models(min_samples: int = 10, proxy_url: str = "http://127.0.0.1:8000"):
    print("\n" + "=" * 55)
    print("  AIWAF Auto-Retraining Engine")
    print("=" * 55)

    norm_path = os.path.join(MODELS_DIR, "X_normal_only.npy")
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    feat_path = os.path.join(MODELS_DIR, "feature_names.pkl")

    if not all(os.path.exists(p) for p in [norm_path, scaler_path, feat_path]):
        print("  [✗] Required base artifacts missing. Retraining aborted.")
        return

    X_normal_orig = np.load(norm_path)
    scaler = joblib.load(scaler_path)
    feature_names = joblib.load(feat_path)

    # 1. Extract new production normal traffic
    X_new = load_new_normal_samples(feature_names, min_samples=min_samples)
    if len(X_new) == 0:
        return

    # 2. Scale new data and concatenate with baseline normal pool
    X_new_scaled = scaler.transform(X_new)
    X_combined = np.vstack([X_normal_orig, X_new_scaled])
    print(f"  Baseline normal rows : {len(X_normal_orig):,}")
    print(f"  New production rows  : {len(X_new):,}")
    print(f"  Combined dataset     : {len(X_combined):,}")

    # 3. Retrain Isolation Forest
    print("\n  [•] Retraining Isolation Forest on updated baseline...")
    iso = IsolationForest(
        contamination=0.03,
        n_estimators=200,
        max_samples="auto",
        random_state=42,
        n_jobs=-1,
    )
    t0 = time.time()
    iso.fit(X_combined)
    iso_pipeline = Pipeline([("scaler", scaler), ("model", iso)])
    joblib.dump(iso_pipeline, os.path.join(MODELS_DIR, "isolation_forest.pkl"), compress=3)
    print(f"  [✓] Isolation Forest updated in {time.time() - t0:.2f}s")

    # 4. Retrain Deep Autoencoder
    print("\n  [•] Retraining Deep Autoencoder...")
    autoencoder = MLPRegressor(
        hidden_layer_sizes=(32, 16, 32),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=256,
        learning_rate="adaptive",
        learning_rate_init=1e-3,
        max_iter=150,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42,
    )
    t0 = time.time()
    autoencoder.fit(X_combined, X_combined)

    # Recalculate 97th percentile reconstruction error threshold
    train_recon = autoencoder.predict(X_combined)
    train_mse = np.mean(np.power(X_combined - train_recon, 2), axis=1)
    new_threshold = float(np.percentile(train_mse, 97))

    ae_pipeline = Pipeline([("scaler", scaler), ("model", autoencoder)])
    joblib.dump(ae_pipeline, os.path.join(MODELS_DIR, "autoencoder.pkl"), compress=3)

    # Save threshold metadata
    with open(os.path.join(REPORTS_DIR, "autoencoder_metrics.json"), "w") as f:
        json.dump({"threshold": new_threshold, "retrained_at": time.time()}, f, indent=2)
    print(f"  [✓] Autoencoder updated in {time.time() - t0:.2f}s (New Threshold: {new_threshold:.5f})")

    # 5. Persist updated normal pool for future training cycles
    np.save(norm_path, X_combined)
    print(f"  [✓] Saved updated normal baseline: {norm_path}")

    # 6. Notify live gateway to hot-reload models without downtime
    try:
        resp = httpx.post(f"{proxy_url}/waf/reload", timeout=5.0)
        if resp.status_code == 200:
            print("  [✓] Live WAF Gateway notified -> Models hot-reloaded successfully!")
        else:
            print(f"  [!] Gateway returned HTTP {resp.status_code} during reload notification.")
    except Exception:
        print("  [i] WAF gateway is not currently running. New weights will load on next startup.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AIWAF Continuous Learning Worker")
    parser.add_argument("--min-samples", type=int, default=5, help="Minimum new normal samples required to retrain")
    parser.add_argument("--proxy-url", type=str, default="http://127.0.0.1:8000", help="Live proxy URL for reload signal")
    args = parser.parse_args()

    retrain_models(min_samples=args.min_samples, proxy_url=args.proxy_url)