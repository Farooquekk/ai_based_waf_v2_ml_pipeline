"""
AIWAF - Exploratory Data Analysis (EDA) Pipeline

Generates publication-quality statistical charts from the hybrid HTTP dataset.
All plots are saved directly to the 02_eda folder. 
"""

import argparse
import os
import sys
import re
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# dynamic path resolution relative to script location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

DEFAULT_DATASET = os.path.join(PROJECT_ROOT, "01_datasets", "hybrid_dataset.csv")
OUTPUT_DIR = SCRIPT_DIR
os.makedirs(OUTPUT_DIR, exist_ok=True)

# academic color palette
ACADEMIC_COLORS = {
    "normal": "#2b8a3e",       # Forest green
    "anomalous": "#c92a2a",    # Dark crimson
    "primary": "#1864ab",      # Slate blue
    "secondary": "#5c7cfa",    # Accent blue
    "neutral": "#6c757d",      # Gray
    "text": "#212529",         # Dark charcoal
    "grid": "#dee2e6",         # Light neutral grid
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


def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        sys.exit(f"Error: File not found at '{path}'")

    print(f"\nLoading dataset from: {path}")
    df = pd.read_csv(path, low_memory=False)

    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_").str.replace("-", "_")

    rename_map = {
        "lenght": "content_length",
        "payload": "content",
        "body": "content",
    }
    df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}, inplace=True)

    if "classification" in df.columns:
        df["classification"] = (
            df["classification"]
            .astype(str).str.strip().str.lower()
            .replace({"0": "normal", "1": "anomalous"})
        )

    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


def print_summary(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)
    print(f"Total duplicate rows: {df.duplicated().sum():,}")
    print("\nMissing values per column:")
    print(df.isnull().sum().to_string())

    if "classification" in df.columns:
        vc = df["classification"].value_counts()
        total = len(df)
        print("\nClass distribution:")
        for cls, cnt in vc.items():
            print(f"  {cls:12s}: {cnt:7,} ({cnt/total*100:5.1f}%)")
    print("=" * 60 + "\n")


def plot_class_distribution(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    vc = df["classification"].value_counts()
    colors = [ACADEMIC_COLORS["normal"] if c == "normal" else ACADEMIC_COLORS["anomalous"] for c in vc.index]

    wedges, texts, autotexts = axes[0].pie(
        vc.values,
        labels=[k.capitalize() for k in vc.index],
        autopct="%1.1f%%",
        colors=colors,
        startangle=140,
        wedgeprops={"edgecolor": "#ffffff", "linewidth": 1.5},
        textprops={"fontsize": 10}
    )
    for at in autotexts:
        at.set_color("#ffffff")
        at.set_fontweight("bold")
    axes[0].set_title("(a) Proportional Split", fontweight="bold", pad=10)

    bars = axes[1].bar(
        [k.capitalize() for k in vc.index],
        vc.values,
        color=colors,
        edgecolor=ACADEMIC_COLORS["bar_edge"],
        linewidth=0.8,
        width=0.5
    )
    for bar, val in zip(bars, vc.values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (max(vc.values) * 0.02),
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=9
        )
    axes[1].set_title("(b) Absolute Request Count", fontweight="bold", pad=10)
    axes[1].set_ylabel("Number of Requests")
    axes[1].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].set_ylim(0, max(vc.values) * 1.15)
    axes[1].grid(axis="y")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "01_class_distribution.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_http_method_distribution(df: pd.DataFrame) -> None:
    # 02. Updated HTTP method usage: frequency sorted with clean non-overlapping labels
    fig, ax = plt.subplots(figsize=(11, 5.3))

    method_order = df["method"].astype(str).str.upper().value_counts().index.tolist()
    pivot = pd.crosstab(df["method"].astype(str).str.upper(), df["classification"])
    
    col_order = [c for c in ["normal", "anomalous"] if c in pivot.columns]
    pivot = pivot.reindex(method_order)[col_order].fillna(0)

    x = np.arange(len(method_order))
    width = 0.38

    for i, col in enumerate(col_order):
        counts = pivot[col].values
        color = ACADEMIC_COLORS["normal"] if col == "normal" else ACADEMIC_COLORS["anomalous"]
        offset = (i - 0.5) * width
        
        bars = ax.bar(
            x + offset,
            counts,
            width,
            label=col.capitalize(),
            color=color,
            edgecolor=ACADEMIC_COLORS["bar_edge"],
            linewidth=0.8,
            alpha=0.9
        )
        
        # Native matplotlib auto-centered labels with comma formatting
        ax.bar_label(
            bars,
            labels=[f"{int(v):,}" if v > 0 else "" for v in counts],
            padding=4,
            fontsize=7.5,
            fontweight="bold"
        )

    ax.set_xticks(x)
    ax.set_xticklabels(method_order)
    ax.set_title("HTTP Method Usage by Request Class", fontweight="bold", pad=14)
    ax.set_xlabel("HTTP Method")
    ax.set_ylabel("Request Count")
    ax.set_ylim(0, max(pivot.max()) * 1.15)
    ax.legend(frameon=True, edgecolor=ACADEMIC_COLORS["grid"])
    ax.grid(axis="y")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "02_http_method_distribution.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_content_length_boxplot(df: pd.DataFrame) -> None:
    # 03. Updated content length boxplot (filtered to body > 0 bytes)
    if "content_length" not in df.columns:
        return

    tmp = df[["classification", "content_length"]].copy()
    tmp["cl_num"] = (
        tmp["content_length"].astype(str)
        .str.extract(r"(\d+)")[0]
        .astype(float)
        .fillna(0)
    )

    # Filter to requests that actually contain a payload
    tmp = tmp[tmp["cl_num"] > 0]
    if tmp.empty:
        return

    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    classes = [c for c in ["normal", "anomalous"] if c in tmp["classification"].unique()]
    data = [tmp[tmp["classification"] == cls]["cl_num"].values for cls in classes]

    try:
        bp = ax.boxplot(
            data,
            tick_labels=[c.capitalize() for c in classes],
            patch_artist=True,
            notch=True,
            showfliers=True,
            flierprops=dict(marker=".", markersize=3, alpha=0.35),
            medianprops=dict(color="#ffffff", linewidth=2)
        )
    except TypeError:
        bp = ax.boxplot(
            data,
            labels=[c.capitalize() for c in classes],
            patch_artist=True,
            notch=True,
            showfliers=True,
            flierprops=dict(marker=".", markersize=3, alpha=0.35),
            medianprops=dict(color="#ffffff", linewidth=2)
        )

    colors = [ACADEMIC_COLORS["normal"], ACADEMIC_COLORS["anomalous"]]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor(ACADEMIC_COLORS["bar_edge"])

    ax.set_yscale("log")
    ax.set_title("Payload Content Length Distribution (Requests with Body > 0 Bytes)", fontweight="bold", pad=12)
    ax.set_ylabel("Content Length (Bytes, Log Scale)")
    ax.set_xlabel("Request Class")
    ax.grid(axis="y")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "03_content_length_boxplot.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_url_length_histogram(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    for cls in ["normal", "anomalous"]:
        if cls in df["classification"].unique():
            lens = df[df["classification"] == cls]["url"].astype(str).apply(len)
            ax.hist(
                lens,
                bins=60,
                alpha=0.6,
                density=True,
                color=ACADEMIC_COLORS[cls],
                label=cls.capitalize(),
                edgecolor="none"
            )

    ax.set_title("URL Length Distribution by Class", fontweight="bold", pad=12)
    ax.set_xlabel("URL Length (Characters)")
    ax.set_ylabel("Probability Density")
    ax.legend(frameon=True, edgecolor=ACADEMIC_COLORS["grid"])
    ax.grid(axis="both")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "04_url_length_histogram.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_special_char_density(df: pd.DataFrame) -> None:
    chars = ["%", "=", "'", "<", ">", "(", ")", ";", "--", "//"]
    classes = [c for c in ["normal", "anomalous"] if c in df["classification"].unique()]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(chars))
    width = 0.35

    for i, cls in enumerate(classes):
        sub = df[df["classification"] == cls]["url"].astype(str)
        means = [sub.str.count(re.escape(c)).mean() for c in chars]
        ax.bar(
            x + (i * width) - (width / 2),
            means,
            width,
            label=cls.capitalize(),
            color=ACADEMIC_COLORS[cls],
            edgecolor=ACADEMIC_COLORS["bar_edge"],
            linewidth=0.7,
            alpha=0.85
        )

    ax.set_xticks(x)
    ax.set_xticklabels(chars, fontsize=10)
    ax.set_title("Special Character Frequency in URLs by Class", fontweight="bold", pad=12)
    ax.set_ylabel("Mean Occurrences per Request")
    ax.set_xlabel("Special Character / Pattern")
    ax.legend(frameon=True, edgecolor=ACADEMIC_COLORS["grid"])
    ax.grid(axis="y")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "05_special_char_frequency.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_attack_keyword_heatmap(df: pd.DataFrame) -> None:
    if "url" not in df.columns:
        return

    keyword_groups = {
        "SQLi": ["select", "union", "where", "drop", "insert", "delete", "--", "1=1"],
        "XSS": ["<script", "alert(", "onerror", "javascript:", "iframe", "onload"],
        "CMDi": ["cmd", "exec", "shell", "/bin/", "wget", "curl", "bash"],
        "PathTrav": ["../", "..\\", "/etc/", "/proc/", "passwd"],
        "Encoding": ["%27", "%3c", "%3e", "%2f", "0x"],
    }

    url_str = df["url"].fillna("").astype(str).str.lower()
    body_str = df["content"].fillna("").astype(str).str.lower() if "content" in df.columns else pd.Series("", index=df.index)
    combined = url_str + " " + body_str

    classes = [c for c in ["normal", "anomalous"] if c in df["classification"].unique()]
    heat = np.zeros((len(keyword_groups), len(classes)))

    for ci, cls in enumerate(classes):
        sub = combined[df["classification"] == cls]
        for gi, (_, kws) in enumerate(keyword_groups.items()):
            hit = sub.apply(lambda u: any(k in str(u) for k in kws)).mean()
            heat[gi, ci] = hit

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(heat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Hit Rate (0.0 - 1.0)")

    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([c.capitalize() for c in classes])
    ax.set_yticks(range(len(keyword_groups)))
    ax.set_yticklabels(list(keyword_groups.keys()))

    for i in range(len(keyword_groups)):
        for j in range(len(classes)):
            val = heat[i, j]
            color = "white" if val > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontweight="bold")

    ax.set_title("Attack Keyword Hit-Rate Heatmap", fontweight="bold", pad=12)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "06_attack_keyword_heatmap.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_missing_values(df: pd.DataFrame) -> None:
    missing = (df.isnull().sum() / len(df) * 100).sort_values(ascending=True)
    missing = missing[missing > 0]

    if missing.empty:
        print("No missing values found across columns.")
        return

    fig, ax = plt.subplots(figsize=(9, max(4, len(missing) * 0.45)))
    bars = ax.barh(
        missing.index,
        missing.values,
        color=ACADEMIC_COLORS["secondary"],
        edgecolor=ACADEMIC_COLORS["bar_edge"],
        linewidth=0.7,
        alpha=0.85
    )
    for bar, val in zip(bars, missing.values):
        ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5)

    ax.set_title("Missing Value Ratio per Column", fontweight="bold", pad=12)
    ax.set_xlabel("Missing Percentage (%)")
    ax.set_xlim(0, 110)
    ax.grid(axis="x")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "07_missing_values.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_top_hosts(df: pd.DataFrame) -> None:
    col = next((c for c in ["host", "hostname"] if c in df.columns), None)
    if col is None or df[col].nunique() <= 1:
        return

    top = df[col].value_counts().head(8).index.tolist()
    sub = df[df[col].isin(top)]

    pivot = pd.crosstab(sub[col], sub["classification"])
    col_order = [c for c in ["normal", "anomalous"] if c in pivot.columns]
    pivot = pivot[col_order]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    pivot.plot(
        kind="barh",
        ax=ax,
        stacked=True,
        color=[ACADEMIC_COLORS["normal"], ACADEMIC_COLORS["anomalous"]],
        edgecolor=ACADEMIC_COLORS["bar_edge"],
        linewidth=0.7,
        alpha=0.9
    )

    ax.set_title("Top Target Hosts by Request Class", fontweight="bold", pad=12)
    ax.set_xlabel("Request Count")
    ax.set_ylabel("Host")
    ax.legend(["Normal", "Anomalous"], frameon=True, edgecolor=ACADEMIC_COLORS["grid"])
    ax.grid(axis="x")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "08_top_hosts.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="AIWAF Phase 1 - Exploratory Data Analysis")
    parser.add_argument("--data", default=DEFAULT_DATASET, help=f"Path to input CSV (default: {DEFAULT_DATASET})")
    args = parser.parse_args()

    df = load_data(args.data)
    print_summary(df)

    print("Generating EDA Visualizations in 02_eda/...")
    plot_class_distribution(df)
    plot_http_method_distribution(df)
    plot_content_length_boxplot(df)
    plot_url_length_histogram(df)
    plot_special_char_density(df)
    plot_attack_keyword_heatmap(df)
    plot_missing_values(df)
    plot_top_hosts(df)

    print(f"\nCompleted successfully. All plots saved to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()