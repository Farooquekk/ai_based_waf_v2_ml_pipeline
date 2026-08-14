import argparse
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# setup directory paths
BASE_DIR = "ai_based_waf_v2_ml_processing_pipeline"
DATASET_DIR = os.path.join(BASE_DIR, "01_datasets")
REPORTS_DIR = "reports"

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# target schema for both datasets
UNIFIED_COLUMNS = [
    "method",
    "url",
    "host",
    "user_agent",
    "content_type",
    "content_length",
    "cookie",
    "accept",
    "content",
    "authorization",
    "referer",
    "origin",
    "classification",
    "source",
]


def normalise_csic(path: str) -> pd.DataFrame:
    # load and clean up csic dataset columns
    print(f"\nLoading CSIC 2010 from: {path}")
    df = pd.read_csv(path, low_memory=False)

    print(f"Raw shape: {df.shape}")
    print(f"Raw columns: {list(df.columns)}")

    # map old headers to standard names
    col_map = {}
    for col in df.columns:
        clean = col.strip()
        lower = clean.lower()

        if lower in ("unnamed: 0", ""):
            col_map[col] = "classification"
        elif lower == "method":
            col_map[col] = "method"
        elif lower == "url":
            col_map[col] = "url"
        elif lower == "host":
            col_map[col] = "host"
        elif lower == "user-agent":
            col_map[col] = "user_agent"
        elif lower == "content-type":
            col_map[col] = "content_type"
        elif lower in ("lenght", "length", "content-length"):
            col_map[col] = "content_length"
        elif lower == "cookie":
            col_map[col] = "cookie"
        elif lower == "accept":
            col_map[col] = "accept"
        elif lower == "content":
            col_map[col] = "content"
        elif lower == "classification":
            col_map[col] = "classification"
        elif lower in (
            "pragma", "cache-control", "accept-encoding",
            "accept-charset", "language", "connection"
        ):
            col_map[col] = "__drop__"
        else:
            col_map[col] = "__drop__"

    df.rename(columns=col_map, inplace=True)

    # remove unused columns
    df = df.drop(
        columns=[c for c in df.columns if col_map.get(c) == "__drop__" or c == "__drop__"],
        errors="ignore"
    )

    # handle duplicate column names if any
    if isinstance(df.columns, pd.Index) and df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated(keep="last")]

    if "classification" not in df.columns:
        sys.exit("Error: Could not find classification column in CSIC dataset.")

    # clean up target labels
    df["classification"] = (
        df["classification"].astype(str).str.strip().str.lower()
        .replace({
            "normal": "normal",
            "anomalous": "anomalous",
            "0": "normal",
            "1": "anomalous",
            "valid": "normal",
            "invalid": "anomalous",
            "benign": "normal",
            "malicious": "anomalous",
        })
    )

    # keep only binary labels
    before = len(df)
    df = df[df["classification"].isin(["normal", "anomalous"])]
    dropped = before - len(df)
    if dropped:
        print(f"Dropped {dropped:,} rows with unrecognised labels")

    # remove http version suffix from urls
    if "url" in df.columns:
        df["url"] = df["url"].astype(str).str.replace(
            r'\s+HTTP/\d+\.\d+\s*$', '', regex=True
        ).str.strip()

    # parse content length numbers
    if "content_length" in df.columns:
        df["content_length"] = (
            pd.to_numeric(
                df["content_length"].astype(str).str.extract(r'(\d+)')[0],
                errors="coerce"
            ).fillna(0).astype(int)
        )

    # fill extra columns not in csic
    for col in ["authorization", "referer", "origin"]:
        df[col] = ""

    df["source"] = "csic_2010"

    # make sure schema matches
    for col in UNIFIED_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    df = df[UNIFIED_COLUMNS].copy()
    df = df.fillna("")

    print(f"After normalisation: {df.shape}")
    vc = df["classification"].value_counts()
    for cls, cnt in vc.items():
        print(f"  {cls:12s}: {cnt:,} ({cnt/len(df)*100:.1f}%)")

    return df


def normalise_synthetic(path: str) -> pd.DataFrame:
    # load and format synthetic dataset
    print(f"\nLoading synthetic dataset from: {path}")
    df = pd.read_csv(path, low_memory=False)

    print(f"Raw shape: {df.shape}")

    # lowercase column names
    df.columns = df.columns.str.strip().str.lower().str.replace("-", "_")

    # clean content length
    if "content_length" in df.columns:
        df["content_length"] = (
            pd.to_numeric(
                df["content_length"].astype(str).str.extract(r'(\d+)')[0],
                errors="coerce"
            ).fillna(0).astype(int)
        )

    df["source"] = "synthetic"

    # ensure standard columns
    for col in UNIFIED_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    df = df[UNIFIED_COLUMNS].copy()
    df = df.fillna("")

    # normalize label values
    df["classification"] = (
        df["classification"].astype(str).str.strip().str.lower()
    )
    before = len(df)
    df = df[df["classification"].isin(["normal", "anomalous"])]
    if len(df) < before:
        print(f"Dropped {before - len(df):,} rows with unrecognised labels")

    print(f"After normalisation: {df.shape}")
    vc = df["classification"].value_counts()
    for cls, cnt in vc.items():
        print(f"  {cls:12s}: {cnt:,} ({cnt/len(df)*100:.1f}%)")

    return df


def merge_datasets(csic_df: pd.DataFrame, synth_df: pd.DataFrame) -> pd.DataFrame:
    # combine both datasets and shuffle
    print("\nMerging datasets...")
    print(f"CSIC 2010: {len(csic_df):,} rows")
    print(f"Synthetic: {len(synth_df):,} rows")

    hybrid = pd.concat([csic_df, synth_df], ignore_index=True)

    # shuffle the rows
    hybrid = hybrid.sample(frac=1, random_state=42).reset_index(drop=True)
    hybrid = hybrid.fillna("")

    hybrid["content_length"] = pd.to_numeric(
        hybrid["content_length"], errors="coerce"
    ).fillna(0).astype(int)

    print("\nMerged dataset summary:")
    print(f"Total rows: {len(hybrid):,}")

    vc = hybrid["classification"].value_counts()
    total = len(hybrid)
    for cls, cnt in vc.items():
        print(f"  {cls:12s}: {cnt:7,} ({cnt/total*100:5.1f}%)")

    src_vc = hybrid["source"].value_counts()
    print("\nBy source:")
    for src, cnt in src_vc.items():
        print(f"  {src:15s}: {cnt:,}")

    # calculate class balance ratio
    n_normal = (hybrid["classification"] == "normal").sum()
    n_anomalous = (hybrid["classification"] == "anomalous").sum()
    ratio = max(n_normal, n_anomalous) / max(min(n_normal, n_anomalous), 1)
    print(f"\nImbalance ratio: {ratio:.2f}x")

    return hybrid


def validate_hybrid(df: pd.DataFrame) -> None:
    # run basic sanity checks
    print("\nData Quality Summary:")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Duplicates: {df.duplicated().sum():,}")
    print(f"Null values: {df.isnull().sum().sum():,}")

    # url length metrics
    url_lens = df["url"].astype(str).apply(len)
    print(f"URL Lengths - Min: {url_lens.min()}, Max: {url_lens.max()}, Mean: {url_lens.mean():.1f}")

    # method stats
    print("\nHTTP Methods:")
    for method, cnt in df["method"].str.upper().value_counts().items():
        print(f"  {method:8s}: {cnt:,}")

    empty_urls = (df["url"].astype(str).str.strip() == "").sum()
    if empty_urls > 0:
        print(f"\nWarning: {empty_urls:,} rows have empty URLs")
    else:
        print("\nAll rows have valid URLs")


# basic theme for plots
PALETTE = {
    "normal": "#2ECC71",
    "anomalous": "#E74C3C",
    "csic": "#3498DB",
    "synthetic": "#F39C12",
    "bg": "#0F1117",
    "panel": "#1A1D27",
    "text": "#EAEAEA",
    "grid": "#2C2F3F",
}
plt.rcParams.update({
    "figure.facecolor": PALETTE["bg"],
    "axes.facecolor": PALETTE["panel"],
    "axes.edgecolor": PALETTE["grid"],
    "axes.labelcolor": PALETTE["text"],
    "xtick.color": PALETTE["text"],
    "ytick.color": PALETTE["text"],
    "text.color": PALETTE["text"],
    "grid.color": PALETTE["grid"],
    "grid.linestyle": "--",
    "grid.alpha": 0.5,
    "font.family": "monospace",
})


def plot_hybrid_overview(df: pd.DataFrame) -> None:
    # plot dataset distributions
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Hybrid Dataset Overview", fontsize=16, fontweight="bold", y=1.01)

    # class breakdown
    ax = axes[0][0]
    vc = df["classification"].value_counts()
    colors = [PALETTE.get(c, PALETTE["text"]) for c in vc.index]
    ax.pie(vc.values, labels=vc.index, autopct="%1.1f%%",
           colors=colors, startangle=140,
           wedgeprops={"edgecolor": PALETTE["bg"], "linewidth": 2},
           textprops={"color": PALETTE["text"]})
    ax.set_title("Class Distribution")

    # source breakdown
    ax = axes[0][1]
    pivot = pd.crosstab(df["source"], df["classification"])
    pivot.plot(kind="bar", ax=ax, stacked=True,
               color=[PALETTE["normal"], PALETTE["anomalous"]],
               edgecolor=PALETTE["bg"], alpha=0.85)
    ax.set_title("Rows by Source")
    ax.set_xlabel("Source")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(facecolor=PALETTE["panel"])
    ax.grid(axis="y")

    # http methods
    ax = axes[1][0]
    methods = df["method"].str.upper().value_counts().head(6)
    bar_colors = [
        PALETTE["csic"], PALETTE["synthetic"],
        PALETTE["normal"], PALETTE["anomalous"],
        PALETTE["text"], PALETTE["grid"]
    ]
    ax.bar(methods.index, methods.values,
           color=bar_colors[:len(methods)],
           edgecolor=PALETTE["bg"], alpha=0.85)
    for i, (idx, val) in enumerate(methods.items()):
        ax.text(i, val + 50, f"{val:,}", ha="center", fontsize=9)
    ax.set_title("HTTP Method Distribution")
    ax.set_ylabel("Count")
    ax.grid(axis="y")

    # url lengths
    ax = axes[1][1]
    for cls in ["normal", "anomalous"]:
        vals = df[df["classification"] == cls]["url"].astype(str).apply(len)
        ax.hist(vals, bins=60, alpha=0.55, density=True,
                color=PALETTE[cls], label=cls, edgecolor="none")
    ax.set_title("URL Length Distribution")
    ax.set_xlabel("Characters")
    ax.set_ylabel("Density")
    ax.legend(facecolor=PALETTE["panel"])
    ax.grid(axis="y")

    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "hybrid_dataset_overview.png")
    plt.savefig(path, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"Saved plot: {path}")


def plot_attack_distribution(df: pd.DataFrame) -> None:
    # plot detected attack categories
    attacks = df[df["classification"] == "anomalous"].copy()
    attacks["url_lower"] = attacks["url"].str.lower()
    attacks["content_lower"] = attacks["content"].str.lower()
    combined = attacks["url_lower"] + " " + attacks["content_lower"]

    categories = {
        "SQL Injection": r"union.{0,20}select|select.{0,30}from|\bdrop\s+table|sleep\s*\(|waitfor",
        "XSS": r"<script|onerror\s*=|javascript:|alert\s*\(|document\.cookie",
        "Path Traversal": r"\.\./|etc/passwd|etc/shadow|windows/system32",
        "Command Inject": r";\s*(cat|ls|whoami|id|wget|curl|bash)|/bin/sh|`[^`]+`",
        "SSRF": r"169\.254\.169\.254|localhost|127\.0\.0\.1|metadata\.google|file://",
        "Log4Shell": r"\$\{jndi:",
        "XXE": r"<!DOCTYPE|<!ENTITY|SYSTEM\s+[\"']",
        "JWT Abuse": r"alg.*none|kid.*\.\.|eyJ[A-Za-z0-9].*forged",
        "GraphQL Abuse": r"__schema|__type|introspection",
        "REST Abuse": r"role.*admin|is_admin.*true|TRACE|CONNECT",
        "CSRF": r"csrf_token=&|csrf_token=invalid|csrf.*bypass",
    }

    counts = {}
    for cat, pattern in categories.items():
        counts[cat] = combined.str.contains(pattern, case=False, regex=True).sum()

    counts = dict(sorted(counts.items(), key=lambda x: x[1], reverse=True))

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("Attack Type Distribution", fontsize=14, fontweight="bold")

    colors = [PALETTE["anomalous"], PALETTE["synthetic"], PALETTE["csic"], PALETTE["normal"]] * 3
    bars = ax.bar(list(counts.keys()), list(counts.values()),
                  color=colors[:len(counts)],
                  edgecolor=PALETTE["bg"], alpha=0.85)
    for bar, val in zip(bars, counts.values()):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 10,
                f"{val:,}", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Occurrences")
    ax.set_xticklabels(list(counts.keys()), rotation=30, ha="right")
    ax.grid(axis="y")
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "hybrid_attack_distribution.png")
    plt.savefig(path, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"Saved plot: {path}")


def main():
    # default output path pointing to ai_based0v2-processing_pipeline/01_dataset/hybrid_final.csv
    default_output = os.path.join(DATASET_DIR, "hybrid_final.csv")

    parser = argparse.ArgumentParser(description="Merge CSIC and synthetic datasets")
    parser.add_argument("--csic", required=True, help="Path to CSIC 2010 CSV")
    parser.add_argument("--synth", required=True, help="Path to synthetic CSV")
    parser.add_argument("--output", default=default_output, help=f"Output path (default: {default_output})")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating plots")
    args = parser.parse_args()

    # check input files
    for path, name in [(args.csic, "CSIC 2010"), (args.synth, "Synthetic")]:
        if not os.path.exists(path):
            sys.exit(f"Error: {name} file not found at {path}")

    # 1. normalize inputs
    csic_df = normalise_csic(args.csic)
    synth_df = normalise_synthetic(args.synth)

    # 2. merge datasets
    hybrid = merge_datasets(csic_df, synth_df)

    # 3. validate results
    validate_hybrid(hybrid)

    # 4. create charts
    if not args.no_plots:
        print("\nGenerating overview plots...")
        plot_hybrid_overview(hybrid)
        plot_attack_distribution(hybrid)

    # 5. save dataset
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    hybrid.to_csv(args.output, index=False)
    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"\nSuccessfully saved to: {args.output} ({size_mb:.1f} MB)")

    return hybrid


if __name__ == "__main__":
    main()