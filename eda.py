"""
eda.py
======
Exploratory Data Analysis for Corporate Financial Distress Prediction.
Generates all EDA charts saved to outputs/eda/.
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from scipy import stats

from data_loader import (
    load_data, ALL_FEATURES, FINANCIAL_FEATURES,
    MARKET_FEATURES, MACRO_FEATURES, TARGET, ALTMAN_FEATURES
)

warnings.filterwarnings("ignore")

OUT = Path("outputs/eda")
OUT.mkdir(parents=True, exist_ok=True)

# ── Consistent palette ──
PALETTE = {"Healthy": "#2E86AB", "Distressed": "#E84855"}
DIST_COLOR = "#E84855"
HEALTH_COLOR = "#2E86AB"
BG = "#F8F9FA"
ACCENT = "#1F3864"


def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": BG,
        "figure.facecolor": "white",
        "axes.labelsize": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })


# ─────────────────────────────────────────────
# 1. CLASS DISTRIBUTION
# ─────────────────────────────────────────────
def plot_class_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Class Distribution — Corporate Financial Distress", fontsize=15, fontweight="bold", color=ACCENT)

    counts = df[TARGET].value_counts()
    labels = ["Healthy", "Distressed"]
    colors = [HEALTH_COLOR, DIST_COLOR]

    # Bar chart
    ax = axes[0]
    bars = ax.bar(labels, [counts[0], counts[1]], color=colors, edgecolor="white", linewidth=2, width=0.5)
    for bar, cnt in zip(bars, [counts[0], counts[1]]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                f"{cnt:,}\n({cnt/len(df):.1%})", ha="center", va="bottom", fontweight="bold", fontsize=11)
    ax.set_title("Sample Counts by Class")
    ax.set_ylabel("Number of Observations")
    ax.set_facecolor(BG)

    # Pie chart
    ax2 = axes[1]
    wedges, texts, autotexts = ax2.pie(
        [counts[0], counts[1]], labels=labels, colors=colors,
        autopct="%1.1f%%", startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 3},
        textprops={"fontsize": 12}
    )
    for at in autotexts:
        at.set_fontweight("bold")
    ax2.set_title("Class Imbalance Ratio")

    plt.tight_layout()
    plt.savefig(OUT / "01_class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ Saved: 01_class_distribution.png")


# ─────────────────────────────────────────────
# 2. FEATURE DISTRIBUTIONS BY CLASS
# ─────────────────────────────────────────────
def plot_feature_distributions(df):
    features = ALTMAN_FEATURES + ["current_ratio", "debt_to_equity", "roa",
                                   "stock_return", "vix", "hy_spread"]
    n = len(features)
    ncols = 4
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(18, nrows * 3.5))
    fig.suptitle("Feature Distributions: Healthy vs Distressed Companies",
                 fontsize=15, fontweight="bold", color=ACCENT, y=1.01)
    axes = axes.flatten()

    healthy = df[df[TARGET] == 0]
    distressed = df[df[TARGET] == 1]

    for i, feat in enumerate(features):
        ax = axes[i]
        for grp, color, label in [(healthy, HEALTH_COLOR, "Healthy"), (distressed, DIST_COLOR, "Distressed")]:
            data = grp[feat].dropna()
            data = data[np.isfinite(data)]
            p5, p95 = np.percentile(data, [1, 99])
            data = data[(data >= p5) & (data <= p95)]
            ax.hist(data, bins=30, alpha=0.55, color=color, label=label, density=True, edgecolor="none")
            if len(data) > 10:
                kde_x = np.linspace(data.min(), data.max(), 200)
                kde = stats.gaussian_kde(data)
                ax.plot(kde_x, kde(kde_x), color=color, linewidth=2)
        ax.set_title(feat.replace("_", " ").title())
        ax.set_facecolor(BG)
        if i == 0:
            ax.legend(fontsize=8)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.savefig(OUT / "02_feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ Saved: 02_feature_distributions.png")


# ─────────────────────────────────────────────
# 3. CORRELATION HEATMAP
# ─────────────────────────────────────────────
def plot_correlation_heatmap(df):
    fig, ax = plt.subplots(figsize=(16, 13))
    corr = df[ALL_FEATURES + [TARGET]].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, center=0, annot=False,
                linewidths=0.3, linecolor="white", ax=ax,
                cbar_kws={"shrink": 0.8, "label": "Pearson r"})

    ax.set_title("Feature Correlation Matrix", fontsize=15, fontweight="bold", color=ACCENT, pad=15)
    plt.tight_layout()
    plt.savefig(OUT / "03_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ Saved: 03_correlation_heatmap.png")


# ─────────────────────────────────────────────
# 4. MISSING VALUES ANALYSIS
# ─────────────────────────────────────────────
def plot_missing_values(df):
    missing = (df[ALL_FEATURES].isnull().sum() / len(df) * 100).sort_values(ascending=True)
    missing = missing[missing > 0]

    if missing.empty:
        print("✓ No missing values found — skipping missing values plot")
        return

    fig, ax = plt.subplots(figsize=(10, max(4, len(missing) * 0.4)))
    bars = ax.barh(missing.index, missing.values, color=DIST_COLOR, alpha=0.8, edgecolor="white")
    for bar, val in zip(bars, missing.values):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=9)
    ax.set_xlabel("Missing Values (%)")
    ax.set_title("Missing Values by Feature", fontsize=13, fontweight="bold", color=ACCENT)
    ax.set_facecolor(BG)
    plt.tight_layout()
    plt.savefig(OUT / "04_missing_values.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ Saved: 04_missing_values.png")


# ─────────────────────────────────────────────
# 5. ALTMAN Z-SCORE ANALYSIS
# ─────────────────────────────────────────────
def plot_altman_analysis(df):
    df = df.copy()
    df["zscore"] = (
        1.2 * df["wc_ta"] +
        1.4 * df["re_ta"] +
        3.3 * df["ebit_ta"] +
        0.6 * df["mve_tl"] +
        1.0 * df["sales_ta"]
    )
    df["zscore_zone"] = pd.cut(
        df["zscore"],
        bins=[-np.inf, 1.81, 2.99, np.inf],
        labels=["Distress Zone\n(Z < 1.81)", "Grey Zone\n(1.81–2.99)", "Safe Zone\n(Z > 2.99)"]
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Altman Z-Score Baseline Analysis", fontsize=15, fontweight="bold", color=ACCENT)

    # Distribution by class
    ax = axes[0]
    for cls, color, label in [(0, HEALTH_COLOR, "Healthy"), (1, DIST_COLOR, "Distressed")]:
        data = df[df[TARGET] == cls]["zscore"].dropna()
        data = data[np.isfinite(data)]
        p1, p99 = np.percentile(data, [1, 99])
        data = data[(data >= p1) & (data <= p99)]
        ax.hist(data, bins=30, alpha=0.6, color=color, label=label, density=True, edgecolor="none")
    ax.axvline(1.81, color="orange", linestyle="--", linewidth=2, label="Distress: 1.81")
    ax.axvline(2.99, color="green", linestyle="--", linewidth=2, label="Safe: 2.99")
    ax.set_title("Z-Score Distribution by Class")
    ax.legend(fontsize=8)
    ax.set_facecolor(BG)

    # Zone breakdown
    ax2 = axes[1]
    zone_dist = df.groupby(["zscore_zone", TARGET]).size().unstack(fill_value=0)
    zone_dist.plot(kind="bar", ax=ax2, color=[HEALTH_COLOR, DIST_COLOR], edgecolor="white", width=0.6)
    ax2.set_title("Z-Score Zones vs Actual Labels")
    ax2.set_xlabel("")
    ax2.tick_params(axis="x", rotation=0)
    ax2.legend(["Healthy", "Distressed"], fontsize=9)
    ax2.set_facecolor(BG)

    # Boxplot
    ax3 = axes[2]
    data_h = df[df[TARGET] == 0]["zscore"].dropna()
    data_d = df[df[TARGET] == 1]["zscore"].dropna()
    data_h = data_h[np.isfinite(data_h)]
    data_d = data_d[np.isfinite(data_d)]
    bp = ax3.boxplot([data_h, data_d], patch_artist=True, notch=True,
                     medianprops={"color": "white", "linewidth": 2.5})
    ax3.set_xticklabels(["Healthy", "Distressed"])
    bp["boxes"][0].set_facecolor(HEALTH_COLOR)
    bp["boxes"][1].set_facecolor(DIST_COLOR)
    ax3.set_title("Z-Score Boxplot by Class")
    ax3.set_ylabel("Altman Z-Score")
    ax3.set_facecolor(BG)

    plt.tight_layout()
    plt.savefig(OUT / "05_altman_zscore.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ Saved: 05_altman_zscore.png")
    return df


# ─────────────────────────────────────────────
# 6. TIME SERIES TRENDS
# ─────────────────────────────────────────────
def plot_temporal_trends(df):
    if "date" not in df.columns:
        print("No date column — skipping temporal plot")
        return

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Temporal Trends in Financial & Market Indicators",
                 fontsize=15, fontweight="bold", color=ACCENT)

    metrics = [
        ("distress_label", "Distress Rate (%)"),
        ("vix", "VIX (Market Volatility)"),
        ("hy_spread", "HY Credit Spread (bps)"),
        ("roa", "Return on Assets (ROA)"),
    ]

    for ax, (metric, title) in zip(axes.flatten(), metrics):
        yearly = df.groupby(["year", TARGET])[metric].mean().unstack()
        if metric == "distress_label":
            trend = df.groupby("year")[metric].mean() * 100
            ax.fill_between(trend.index, trend.values, alpha=0.3, color=DIST_COLOR)
            ax.plot(trend.index, trend.values, color=DIST_COLOR, linewidth=2.5, marker="o")
        else:
            for cls, color, label in [(0, HEALTH_COLOR, "Healthy"), (1, DIST_COLOR, "Distressed")]:
                if cls in yearly.columns:
                    ax.plot(yearly.index, yearly[cls], color=color, linewidth=2.5,
                            marker="o", markersize=5, label=label)
            ax.legend(fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("Year")
        ax.set_facecolor(BG)

    plt.tight_layout()
    plt.savefig(OUT / "06_temporal_trends.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ Saved: 06_temporal_trends.png")


# ─────────────────────────────────────────────
# 7. FEATURE IMPORTANCE PREVIEW (Univariate)
# ─────────────────────────────────────────────
def plot_univariate_importance(df):
    results = []
    for feat in ALL_FEATURES:
        h = df[df[TARGET] == 0][feat].dropna()
        d = df[df[TARGET] == 1][feat].dropna()
        h = h[np.isfinite(h)]
        d = d[np.isfinite(d)]
        if len(h) < 10 or len(d) < 10:
            continue
        stat, pval = stats.mannwhitneyu(h, d, alternative="two-sided")
        effect = abs(h.mean() - d.mean()) / (h.std() + d.std() + 1e-9)
        results.append({"feature": feat, "effect_size": effect, "pvalue": pval})

    res_df = pd.DataFrame(results).sort_values("effect_size", ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = [DIST_COLOR if p < 0.05 else "#AAAAAA" for p in res_df["pvalue"]]
    bars = ax.barh(res_df["feature"], res_df["effect_size"], color=colors, edgecolor="white", alpha=0.85)
    ax.set_title("Univariate Feature Discrimination (Mann-Whitney Effect Size)\nRed = Statistically Significant (p<0.05)",
                 fontsize=12, fontweight="bold", color=ACCENT)
    ax.set_xlabel("Effect Size (|Δmean| / pooled std)")
    ax.set_facecolor(BG)
    plt.tight_layout()
    plt.savefig(OUT / "07_univariate_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ Saved: 07_univariate_importance.png")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def run_eda(df=None):
    set_style()
    if df is None:
        df = load_data(force_synthetic=True)
    print(f"\n{'='*50}")
    print("EXPLORATORY DATA ANALYSIS")
    print(f"{'='*50}")
    print(f"Dataset shape: {df.shape}")
    print(f"Distress rate: {df[TARGET].mean():.2%}")
    print(f"Companies: {df['company_id'].nunique() if 'company_id' in df.columns else 'N/A'}")
    print(f"{'='*50}\n")

    plot_class_distribution(df)
    plot_feature_distributions(df)
    plot_correlation_heatmap(df)
    plot_missing_values(df)
    df_z = plot_altman_analysis(df)
    plot_temporal_trends(df)
    plot_univariate_importance(df)

    print(f"\n✅ EDA complete. All charts saved to: {OUT.resolve()}")
    return df


if __name__ == "__main__":
    run_eda()
