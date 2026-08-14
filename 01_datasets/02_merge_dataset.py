"""
AIWAF - Dataset Merger & Standardizer (Academic / Thesis Edition)

Merges CSIC 2010 and synthetic HTTP requests into hybrid_dataset.csv.
Performs data validation and exports high-resolution (300 DPI) publication-grade figures.
"""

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
DATASET_DIR = "01_datasets"
REPORTS_DIR = "01_datasets"

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# target unified schema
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
    print(f"\nLoading CSIC 2010 from: {path}")
    df = pd.read_csv(path, low_memory=False)

    print(f"Raw shape: {df.shape}")
    print(f"Raw columns: {list(df.columns)}")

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

    df = df.drop(
        columns=[c for c in df.columns if col_map.get(c) == "__drop__" or c == "__drop__"],
        errors="ignore"
    )

    if isinstance(df.columns, pd.Index) and df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated(keep="last")]

    if "classification" not in df.columns:
        sys.exit("Error: Could not find classification column in CSIC dataset.")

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

    before = len(df)
    df = df[df["classification"].isin(["normal", "anomalous"])]
    dropped = before - len(df)
    if dropped:
        print(f"Dropped {dropped:,} rows with unrecognised labels")

    if "url" in df.columns:
        df["url"] = df["url"].astype(str).str.replace(
            r'\s+HTTP/\d+\.\d+\s*$', '', regex=True
        ).str.strip()

    if "content_length" in df.columns:
        df["content_length"] = (
            pd.to_numeric(
                df["content_length"].astype(str).str.extract(r'(\d+)')[0],
                errors="coerce"
            ).fillna(0).astype(int)
        )

    for col in ["authorization", "referer", "origin"]:
        df[col] = ""

    df["source"] = "csic_2010"

    for col in UNIFIED_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    df = df[UNIFIED_COLUMNS].copy()
    df = df.fillna("")

    print(f"After normalisation: {df.shape}")
    vc = df["classification"].value_counts()
    for cls, cnt in vc.items():
        print(f"  {cls:12s}: {cnt:,} ({cnt/len(df)*100:.1f}%)")

    return df


def normalise_synthetic(path: str) -> pd.DataFrame:
    print(f"\nLoading synthetic dataset from: {path}")
    df = pd.read_csv(path, low_memory=False)

    print(f"Raw shape: {df.shape}")

    df.columns = df.columns.str.strip().str.lower().str.replace("-", "_")

    if "content_length" in df.columns:
        df["content_length"] = (
            pd.to_numeric(
                df["content_length"].astype(str).str.extract(r'(\d+)')[0],
                errors="coerce"
            ).fillna(0).astype(int)
        )

    df["source"] = "synthetic"

    for col in UNIFIED_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    df = df[UNIFIED_COLUMNS].copy()
    df = df.fillna("")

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
        print(f"  {cls:12s}: {cnt:,} ({cnt/len(df)*100:.1f}%)")

    return df


def merge_datasets(csic_df: pd.DataFrame, synth_df: pd.DataFrame) -> pd.DataFrame:
    print("\nMerging datasets...")
    print(f"CSIC 2010: {len(csic_df):,} rows")
    print(f"Synthetic: {len(synth_df):,} rows")

    hybrid = pd.concat([csic_df, synth_df], ignore_index=True)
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
        print(f"  {cls:12s}: {cnt:7,} ({cnt/total*100:5.1f}%)")

    src_vc = hybrid["source"].value_counts()
    print("\nBy source:")
    for src, cnt in src_vc.items():
        print(f"  {src:15s}: {cnt:,}")

    n_normal = (hybrid["classification"] == "normal").sum()
    n_anomalous = (hybrid["classification"] == "anomalous").sum()
    ratio = max(n_normal, n_anomalous) / max(min(n_normal, n_anomalous), 1)
    print(f"\nImbalance ratio: {ratio:.2f}x")

    return hybrid


def validate_hybrid(df: pd.DataFrame) -> None:
    print("\nData Quality Summary:")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Duplicates: {df.duplicated().sum():,}")
    print(f"Null values: {df.isnull().sum().sum():,}")

    url_lens = df["url"].astype(str).apply(len)
    print(f"URL Lengths - Min: {url_lens.min()}, Max: {url_lens.max()}, Mean: {url_lens.mean():.1f}")

    print("\nHTTP Methods:")
    for method, cnt in df["method"].str.upper().value_counts().items():
        print(f"  {method:8s}: {cnt:,}")

    empty_urls = (df["url"].astype(str).str.strip() == "").sum()
    if empty_urls > 0:
        print(f"\nWarning: {empty_urls:,} rows have empty URLs")
    else:
        print("\nAll rows have valid URLs")


# Academic Style Constants
ACADEMIC_COLORS = {
    "normal": "#2b8a3e",       # Forest Green
    "anomalous": "#c92a2a",    # Dark Crimson
    "primary": "#1864ab",      # Publication Blue
    "secondary": "#5c7cfa",    # Slate Blue
    "text": "#212529",         # Dark Charcoal
    "grid": "#dee2e6",         # Soft Grid
    "bar_edge": "#343a40"
}

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#495057",
    "axes.linewidth": 0.9,
    "axes.labelcolor": ACADEMIC_COLORS["text"],
    "axes.labelsize": 10.5,
    "axes.titlesize": 11.5,
    "xtick.color": ACADEMIC_COLORS["text"],
    "ytick.color": ACADEMIC_COLORS["text"],
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "text.color": ACADEMIC_COLORS["text"],
    "grid.color": ACADEMIC_COLORS["grid"],
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.8,
    "font.family": "serif",
})


def plot_hybrid_overview(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    # 1. Class distribution (Pie chart)
    ax = axes[0][0]
    vc = df["classification"].value_counts()
    colors = [ACADEMIC_COLORS["normal"] if c == "normal" else ACADEMIC_COLORS["anomalous"] for c in vc.index]
    wedges, texts, autotexts = ax.pie(
        vc.values,
        labels=[label.capitalize() for label in vc.index],
        autopct="%1.1f%%",
        colors=colors,
        startangle=140,
        wedgeprops={"edgecolor": "#ffffff", "linewidth": 1.5},
        textprops={"fontsize": 10}
    )
    for at in autotexts:
        at.set_color("#ffffff")
        at.set_fontweight("bold")
    ax.set_title("(a) Binary Class Distribution", pad=10, fontweight="bold")

    # 2. Rows by Source (Stacked bar)
    ax = axes[0][1]
    pivot = pd.crosstab(df["source"], df["classification"])
    col_order = [c for c in ["normal", "anomalous"] if c in pivot.columns]
    pivot = pivot[col_order]
    
    pivot.plot(
        kind="bar",
        ax=ax,
        stacked=True,
        color=[ACADEMIC_COLORS["normal"], ACADEMIC_COLORS["anomalous"]],
        edgecolor=ACADEMIC_COLORS["bar_edge"],
        linewidth=0.7,
        alpha=0.9
    )
    ax.set_title("(b) Request Volume by Source Dataset", pad=10, fontweight="bold")
    ax.set_xlabel("Source Dataset")
    ax.set_ylabel("Request Count")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(["Normal", "Anomalous"], frameon=True, edgecolor=ACADEMIC_COLORS["grid"])
    ax.grid(axis="y")

    # 3. HTTP Methods
    ax = axes[1][0]
    methods = df["method"].str.upper().value_counts().head(6)
    bars = ax.bar(
        methods.index,
        methods.values,
        color=ACADEMIC_COLORS["primary"],
        edgecolor=ACADEMIC_COLORS["bar_edge"],
        linewidth=0.7,
        alpha=0.85
    )
    for bar, val in zip(bars, methods.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (max(methods.values) * 0.02),
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=8.5
        )
    ax.set_title("(c) HTTP Method Distribution", pad=10, fontweight="bold")
    ax.set_xlabel("HTTP Verb")
    ax.set_ylabel("Request Count")
    ax.set_ylim(0, max(methods.values) * 1.15)
    ax.grid(axis="y")

    # 4. URL Lengths
    ax = axes[1][1]
    for cls, label in [("normal", "Normal"), ("anomalous", "Anomalous")]:
        vals = df[df["classification"] == cls]["url"].astype(str).apply(len)
        ax.hist(
            vals,
            bins=50,
            alpha=0.6,
            density=True,
            color=ACADEMIC_COLORS[cls],
            label=label,
            edgecolor="none"
        )
    ax.set_title("(d) URL Length Density Distribution", pad=10, fontweight="bold")
    ax.set_xlabel("Length (Characters)")
    ax.set_ylabel("Density")
    ax.legend(frameon=True, edgecolor=ACADEMIC_COLORS["grid"])
    ax.grid(axis="both")

    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "hybrid_dataset_overview.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved publication figure: {path}")


def plot_attack_distribution(df: pd.DataFrame) -> None:
    # Look only at malicious/anomalous rows
    attacks = df[df["classification"] == "anomalous"].copy()
    
    url_target = attacks["url"].astype(str).str.lower()
    body_target = attacks["content"].astype(str).str.lower()
    combined = url_target + " " + body_target

    # Specific signature categories
    categories = {
        "SQL Injection": r"union.{0,20}select|select.{0,30}from|\bdrop\s+table|sleep\s*\(|waitfor|' or '|1=1",
        "Cross-Site Scripting (XSS)": r"<script|onerror\s*=|javascript:|alert\s*\(|document\.cookie|<img|<svg",
        "Path Traversal": r"\.\./|etc/passwd|etc/shadow|windows/system32|win\.ini",
        "Command Injection": r";\s*(cat|ls|whoami|id|wget|curl|bash)|/bin/sh|`[^`]+`|powershell",
        "SSRF": r"169\.254\.169\.254|metadata\.google|file://|gopher://|dict://",
        "Log4Shell": r"\$\{jndi:",
        "XXE Injection": r"<!DOCTYPE|<!ENTITY|SYSTEM\s+[\"']",
        "JWT Exploitation": r"alg.*none|kid.*\.\.|eyJ[A-Za-z0-9].*forged",
        "GraphQL Abuse": r"__schema|__type|introspection",
        "REST API Abuse": r"role.*admin|is_admin.*true|TRACE|CONNECT",
        "CSRF Signals": r"csrf_token=&|csrf_token=invalid|csrf.*bypass",
    }

    matched_mask = pd.Series(False, index=attacks.index)
    counts = {}

    # Count specific matches
    for cat, pattern in categories.items():
        match = combined.str.contains(pattern, case=False, regex=True)
        counts[cat] = match.sum()
        matched_mask = matched_mask | match

    # Add CSIC 2010 Anomalies that were not captured by specific modern signatures
    csic_unmatched = (attacks["source"] == "csic_2010") & (~matched_mask)
    counts["CSIC 2010 Anomalies (General/Tampering)"] = csic_unmatched.sum()

    # Sort ascending for clean horizontal presentation
    counts = dict(sorted(counts.items(), key=lambda x: x[1], reverse=False))

    fig, ax = plt.subplots(figsize=(10, 6))

    # Highlight CSIC baseline vs synthetic vectors with distinct publication tones
    bar_colors = [
        "#4263eb" if k != "CSIC 2010 Anomalies (General/Tampering)" else "#d9480f"
        for k in counts.keys()
    ]

    bars = ax.barh(
        list(counts.keys()),
        list(counts.values()),
        color=bar_colors,
        edgecolor=ACADEMIC_COLORS["bar_edge"],
        linewidth=0.7,
        height=0.65,
        alpha=0.85
    )

    for bar, val in zip(bars, counts.values()):
        ax.text(
            bar.get_width() + (max(counts.values()) * 0.015),
            bar.get_y() + bar.get_height() / 2,
            f"{val:,}",
            ha="left",
            va="center",
            fontsize=8.5
        )

    ax.set_title("Distribution of Attack Vectors & Anomalies in Hybrid Dataset", pad=12, fontweight="bold")
    ax.set_xlabel("Identified Request Count")
    ax.set_ylabel("Attack / Anomaly Category")
    ax.set_xlim(0, max(counts.values()) * 1.15)
    ax.grid(axis="x")

    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "hybrid_attack_distribution.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved updated figure with CSIC anomalies accounted for: {path}")

def main():
    default_output = os.path.join(DATASET_DIR, "hybrid_dataset.csv")

    parser = argparse.ArgumentParser(description="Merge CSIC and synthetic datasets")
    parser.add_argument("--csic", required=True, help="Path to CSIC 2010 CSV")
    parser.add_argument("--synth", required=True, help="Path to synthetic CSV")
    parser.add_argument("--output", default=default_output, help=f"Output path (default: {default_output})")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating plots")
    args = parser.parse_args()

    for path, name in [(args.csic, "CSIC 2010"), (args.synth, "Synthetic")]:
        if not os.path.exists(path):
            sys.exit(f"Error: {name} file not found at {path}")

    csic_df = normalise_csic(args.csic)
    synth_df = normalise_synthetic(args.synth)

    hybrid = merge_datasets(csic_df, synth_df)
    validate_hybrid(hybrid)

    if not args.no_plots:
        print("\nGenerating publication figures...")
        plot_hybrid_overview(hybrid)
        plot_attack_distribution(hybrid)

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    hybrid.to_csv(args.output, index=False)
    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"\nSuccessfully saved to: {args.output} ({size_mb:.1f} MB)")

    return hybrid


if __name__ == "__main__":
    main()