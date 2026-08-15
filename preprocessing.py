"""
preprocessing.py
================
Feature engineering, train/test splitting, SMOTE, and Altman Z-Score baseline.
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, roc_auc_score, f1_score,
    matthews_corrcoef, confusion_matrix, roc_curve, precision_recall_curve
)

from data_loader import ALL_FEATURES, ALTMAN_FEATURES, TARGET

warnings.filterwarnings("ignore")

OUT = Path("outputs")
OUT.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# 1. FEATURE ENGINEERING
# ─────────────────────────────────────────────
def engineer_features(df):
    """Add lag features, rolling statistics, and interaction terms."""
    df = df.copy()

    if "company_id" in df.columns and "date" in df.columns:
        df = df.sort_values(["company_id", "date"])
        group = df.groupby("company_id")

        # Lag features (previous quarter)
        for feat in ["roa", "debt_to_equity", "current_ratio", "stock_return"]:
            if feat in df.columns:
                df[f"{feat}_lag1"] = group[feat].shift(1)
                df[f"{feat}_lag2"] = group[feat].shift(2)

        # Rolling means (4-quarter window)
        for feat in ["roa", "ebit_ta", "stock_volatility"]:
            if feat in df.columns:
                df[f"{feat}_roll4"] = group[feat].transform(lambda x: x.rolling(4, min_periods=2).mean())

        # Change rates
        for feat in ["revenue", "total_assets"]:
            if feat in df.columns:
                df[f"{feat}_growth"] = group[feat].pct_change()

    # Interaction terms
    if "leverage" in df.columns and "vix" in df.columns:
        df["leverage_x_vix"] = df["leverage"] * df["vix"]
    if "debt_to_equity" in df.columns and "hy_spread" in df.columns:
        df["debt_x_hyspr"] = df["debt_to_equity"] * df["hy_spread"]

    return df


def get_feature_cols(df):
    """Get all available feature columns after engineering."""
    exclude = {"company_id", "date", TARGET, "year",
               "revenue", "ebit", "net_income", "total_assets",
               "total_liabilities", "total_equity", "current_assets",
               "current_liabilities", "retained_earnings", "operating_cf", "market_cap",
               "zscore", "zscore_zone"}
    return [c for c in df.columns if c not in exclude and df[c].dtype in [np.float64, np.int64, float, int]]


# ─────────────────────────────────────────────
# 2. TRAIN/TEST SPLIT (Time-aware)
# ─────────────────────────────────────────────
def time_aware_split(df, test_size=0.2):
    """
    Walk-forward split: train on earlier periods, test on later.
    Prevents data leakage across time.
    """
    if "date" in df.columns:
        df = df.sort_values("date")
        cutoff_idx = int(len(df) * (1 - test_size))
        train = df.iloc[:cutoff_idx]
        test = df.iloc[cutoff_idx:]
        print(f"Time-aware split: train={len(train)}, test={len(test)}")
        print(f"  Train period: {df['date'].iloc[0].date()} → {df['date'].iloc[cutoff_idx-1].date()}")
        print(f"  Test period:  {df['date'].iloc[cutoff_idx].date()} → {df['date'].iloc[-1].date()}")
    else:
        train, test = train_test_split(df, test_size=test_size, random_state=42, stratify=df[TARGET])
        print(f"Random stratified split: train={len(train)}, test={len(test)}")

    return train, test


def prepare_xy(train, test, feature_cols):
    """Extract X, y arrays from train/test DataFrames."""
    X_train = train[feature_cols].values
    y_train = train[TARGET].values
    X_test = test[feature_cols].values
    y_test = test[TARGET].values
    return X_train, y_train, X_test, y_test


# ─────────────────────────────────────────────
# 3. PREPROCESSING PIPELINE
# ─────────────────────────────────────────────
def build_preprocessor():
    """Impute → Scale pipeline."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def build_smote_pipeline(classifier):
    """Full pipeline: impute → scale → SMOTE → classifier."""
    try:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
    except ModuleNotFoundError as exc:
        raise ImportError(
            "imbalanced-learn is required to build a SMOTE pipeline. "
            "Install it with `pip install imbalanced-learn` or use `build_preprocessor()` instead."
        ) from exc

    return ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=42, k_neighbors=5)),
        ("clf", classifier),
    ])


# ─────────────────────────────────────────────
# 4. ALTMAN Z-SCORE BASELINE
# ─────────────────────────────────────────────
def compute_zscore(df):
    """
    Altman Z-Score (1968):
    Z = 1.2*X1 + 1.4*X2 + 3.3*X3 + 0.6*X4 + 1.0*X5
    X1 = WC/TA, X2 = RE/TA, X3 = EBIT/TA, X4 = MVE/TL, X5 = Sales/TA
    Distress zone: Z < 1.81
    """
    df = df.copy()
    df["zscore"] = (
        1.2 * df["wc_ta"].fillna(0) +
        1.4 * df["re_ta"].fillna(0) +
        3.3 * df["ebit_ta"].fillna(0) +
        0.6 * df["mve_tl"].fillna(0) +
        1.0 * df["sales_ta"].fillna(0)
    )
    df["zscore_pred"] = (df["zscore"] < 1.81).astype(int)
    return df


def evaluate_baseline(df_test):
    """Evaluate Altman Z-Score baseline on test set."""
    df_z = compute_zscore(df_test)
    y_true = df_z[TARGET].values
    y_pred = df_z["zscore_pred"].values
    y_score = -df_z["zscore"].values  # Higher Z = lower distress risk

    results = {
        "model": "Altman Z-Score (Baseline)",
        "auc_roc": roc_auc_score(y_true, y_score),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "report": classification_report(y_true, y_pred, target_names=["Healthy", "Distressed"]),
        "y_true": y_true,
        "y_pred": y_pred,
        "y_score": y_score,
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }
    return results


# ─────────────────────────────────────────────
# 5. EVALUATION UTILITIES
# ─────────────────────────────────────────────
def evaluate_model(model, X_test, y_test, model_name="Model"):
    """Comprehensive model evaluation."""
    y_pred = model.predict(X_test)
    try:
        y_score = model.predict_proba(X_test)[:, 1]
    except Exception:
        y_score = y_pred.astype(float)

    results = {
        "model": model_name,
        "auc_roc": roc_auc_score(y_test, y_score),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_test, y_pred),
        "report": classification_report(y_test, y_pred, target_names=["Healthy", "Distressed"]),
        "y_true": y_test,
        "y_pred": y_pred,
        "y_score": y_score,
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }
    print(f"\n{'─'*40}")
    print(f"  {model_name}")
    print(f"{'─'*40}")
    print(f"  AUC-ROC : {results['auc_roc']:.4f}")
    print(f"  F1 Score: {results['f1']:.4f}")
    print(f"  MCC     : {results['mcc']:.4f}")
    print(results["report"])
    return results


def plot_evaluation_summary(all_results, feature_names=None):
    """Plot ROC curves, confusion matrices, and metric comparison for all models."""
    import matplotlib.patches as mpatches
    n = len(all_results)
    colors = ["#AAAAAA", "#2E86AB", "#E84855", "#27AE60", "#8E44AD"]

    fig = plt.figure(figsize=(18, 12))
    fig.suptitle("Model Evaluation Summary", fontsize=16, fontweight="bold", color="#1F3864")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    # ── ROC Curves ──
    ax_roc = fig.add_subplot(gs[0, 0])
    for i, res in enumerate(all_results):
        fpr, tpr, _ = roc_curve(res["y_true"], res["y_score"])
        ax_roc.plot(fpr, tpr, color=colors[i], linewidth=2.5,
                    label=f"{res['model']} (AUC={res['auc_roc']:.3f})")
    ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    ax_roc.set_title("ROC Curves")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(fontsize=7.5)
    ax_roc.set_facecolor("#F8F9FA")

    # ── Precision-Recall Curves ──
    ax_pr = fig.add_subplot(gs[0, 1])
    for i, res in enumerate(all_results):
        prec, rec, _ = precision_recall_curve(res["y_true"], res["y_score"])
        ax_pr.plot(rec, prec, color=colors[i], linewidth=2.5, label=res["model"])
    ax_pr.set_title("Precision-Recall Curves")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(fontsize=7.5)
    ax_pr.set_facecolor("#F8F9FA")

    # ── Metric Comparison Bar Chart ──
    ax_bar = fig.add_subplot(gs[0, 2])
    metrics = ["auc_roc", "f1", "mcc"]
    metric_labels = ["AUC-ROC", "F1 Score", "MCC"]
    x = np.arange(len(metrics))
    w = 0.8 / n
    for i, res in enumerate(all_results):
        vals = [res[m] for m in metrics]
        ax_bar.bar(x + i * w - (n - 1) * w / 2, vals, width=w,
                   color=colors[i], label=res["model"], edgecolor="white", alpha=0.88)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(metric_labels)
    ax_bar.set_ylim(0, 1.1)
    ax_bar.set_title("Metric Comparison")
    ax_bar.legend(fontsize=7.5)
    ax_bar.set_facecolor("#F8F9FA")

    # ── Confusion Matrices ──
    positions = [gs[1, 0], gs[1, 1], gs[1, 2]]
    for i, (res, pos) in enumerate(zip(all_results[:3], positions)):
        ax_cm = fig.add_subplot(pos)
        cm = res["confusion_matrix"]
        sns_colors = ["#D6EAF8", "#2E86AB"] if i == 0 else (
            ["#FADBD8", "#E84855"] if i == 1 else ["#D5F5E3", "#27AE60"])
        im = ax_cm.imshow(cm, cmap=plt.cm.Blues, aspect="auto")
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["Predicted\nHealthy", "Predicted\nDistressed"])
        ax_cm.set_yticklabels(["Actual\nHealthy", "Actual\nDistressed"])
        for r in range(2):
            for c in range(2):
                ax_cm.text(c, r, str(cm[r, c]), ha="center", va="center",
                           fontsize=14, fontweight="bold",
                           color="white" if cm[r, c] > cm.max() / 2 else "black")
        ax_cm.set_title(f"Confusion Matrix\n{res['model']}", fontsize=10)

    plt.savefig(OUT / "model_evaluation_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ Saved: model_evaluation_summary.png")
