"""
interpretability.py
===================
SHAP-based model interpretability for the best-performing ML model.
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import shap
import joblib
from pathlib import Path

warnings.filterwarnings("ignore")

OUT = Path("outputs/shap")
OUT.mkdir(parents=True, exist_ok=True)

ACCENT = "#1F3864"
DIST_COLOR = "#E84855"
HEALTH_COLOR = "#2E86AB"


# ─────────────────────────────────────────────
# 1. COMPUTE SHAP VALUES
# ─────────────────────────────────────────────
def _normalize_shap_values(shap_values, X_proc):
    """Normalize SHAP output to a (n_samples, n_features) array for binary models."""
    if isinstance(shap_values, list):
        if len(shap_values) == 2:
            shap_values = shap_values[1]
        else:
            for arr in shap_values:
                if isinstance(arr, np.ndarray) and arr.shape == (X_proc.shape[0], X_proc.shape[1]):
                    shap_values = arr
                    break
            else:
                shap_values = np.asarray(shap_values)

    shap_values = np.asarray(shap_values)

    if shap_values.ndim == 3:
        if shap_values.shape[0] == 2 and shap_values.shape[1] == X_proc.shape[0]:
            shap_values = shap_values[1]
        elif shap_values.shape[1] == 2 and shap_values.shape[0] == X_proc.shape[0]:
            shap_values = shap_values[:, 1, :]
        elif shap_values.shape[2] == 2 and shap_values.shape[0] == X_proc.shape[0]:
            shap_values = shap_values[:, :, 1]

    if shap_values.ndim == 2 and shap_values.shape == (X_proc.shape[1], X_proc.shape[0]):
        shap_values = shap_values.T

    if shap_values.ndim != 2:
        raise ValueError(
            f"Unable to normalize SHAP values to 2D array, got shape {shap_values.shape}."
        )

    return shap_values


def compute_shap_values(model_pipeline, X_test, feature_names):
    """
    Extract the classifier from pipeline, preprocess X_test,
    then compute SHAP values using TreeExplainer or KernelExplainer.
    """
    # Preprocess through pipeline steps (imputer + scaler, skip SMOTE + clf)
    steps = model_pipeline.steps
    X_proc = X_test.copy()
    for step_name, step in steps[:-1]:  # all steps except classifier
        if hasattr(step, "transform") and step_name != "smote":
            try:
                X_proc = step.transform(X_proc)
            except Exception:
                pass

    clf = model_pipeline.named_steps.get("clf", model_pipeline[-1])
    clf_name = type(clf).__name__

    print(f"Computing SHAP values for: {clf_name}")

    try:
        if "XGB" in clf_name or "Forest" in clf_name or "Tree" in clf_name:
            explainer = shap.TreeExplainer(clf)
            shap_values = explainer.shap_values(X_proc)
        else:
            background = shap.sample(X_proc, min(100, len(X_proc)), random_state=42)
            explainer = shap.KernelExplainer(clf.predict_proba, background)
            shap_values = explainer.shap_values(X_proc[:200], nsamples=100)
    except Exception as e:
        print(f"SHAP computation warning: {e}. Using KernelExplainer fallback.")
        background = shap.sample(X_proc, min(50, len(X_proc)), random_state=42)
        explainer = shap.KernelExplainer(
            lambda x: clf.predict_proba(x)[:, 1], background
        )
        shap_values = explainer.shap_values(X_proc[:100], nsamples=50)

    shap_values = _normalize_shap_values(shap_values, X_proc)
    print(f"Normalized SHAP values shape: {shap_values.shape}")

    return shap_values, X_proc, explainer


# ─────────────────────────────────────────────
# 2. GLOBAL FEATURE IMPORTANCE (SHAP)
# ─────────────────────────────────────────────
def plot_shap_summary(shap_values, X_proc, feature_names, model_name="Best Model"):
    """Bar chart of mean |SHAP| values — global feature importance."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    feat_imp = pd.Series(mean_abs, index=feature_names).sort_values(ascending=True).tail(20)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = [DIST_COLOR if v > feat_imp.median() else "#AAAAAA" for v in feat_imp.values]
    bars = ax.barh(feat_imp.index, feat_imp.values, color=colors, edgecolor="white", alpha=0.88)

    for bar, val in zip(bars, feat_imp.values):
        ax.text(bar.get_width() + 0.0005, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=8)

    ax.set_title(f"SHAP Global Feature Importance\n{model_name} — Top 20 Features",
                 fontsize=13, fontweight="bold", color=ACCENT)
    ax.set_xlabel("Mean |SHAP Value| (impact on distress prediction)")
    ax.set_facecolor("#F8F9FA")
    plt.tight_layout()
    plt.savefig(OUT / "shap_global_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ Saved: shap_global_importance.png")
    return feat_imp


# ─────────────────────────────────────────────
# 3. SHAP BEE SWARM PLOT
# ─────────────────────────────────────────────
def plot_shap_beeswarm(shap_values, X_proc, feature_names, model_name="Best Model"):
    """SHAP beeswarm — shows direction and magnitude per sample."""
    try:
        top_idx = np.argsort(np.abs(shap_values).mean(axis=0))[-15:]
        sv_top = shap_values[:, top_idx]
        feat_top = [feature_names[i] for i in top_idx]

        fig, ax = plt.subplots(figsize=(11, 8))
        expl = shap.Explanation(
            values=sv_top,
            data=X_proc[:, top_idx],
            feature_names=feat_top
        )
        shap.plots.beeswarm(expl, max_display=15, show=False)
        plt.title(f"SHAP Beeswarm Plot — {model_name}", fontsize=13, fontweight="bold", color=ACCENT)
        plt.tight_layout()
        plt.savefig(OUT / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("✓ Saved: shap_beeswarm.png")
    except Exception as e:
        print(f"Beeswarm plot skipped: {e}")


# ─────────────────────────────────────────────
# 4. SHAP WATERFALL (Single Prediction)
# ─────────────────────────────────────────────
def plot_shap_waterfall(shap_values, X_proc, feature_names, explainer,
                        sample_idx=None, model_name="Best Model"):
    """Waterfall plot explaining a single company prediction."""
    if sample_idx is None:
        sample_idx = 0

    try:
        sv_single = shap_values[sample_idx]
        top_idx = np.argsort(np.abs(sv_single))[-12:]

        fig, ax = plt.subplots(figsize=(11, 7))
        feat_top = [feature_names[i] for i in top_idx]
        sv_top = sv_single[top_idx]
        base_val = getattr(explainer, "expected_value", 0)
        if isinstance(base_val, (list, np.ndarray)):
            base_val = base_val[1] if len(base_val) > 1 else base_val[0]

        colors = [DIST_COLOR if v > 0 else HEALTH_COLOR for v in sv_top]
        y_pos = range(len(feat_top))
        ax.barh(y_pos, sv_top, color=colors, edgecolor="white", alpha=0.88)
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(feat_top, fontsize=9)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"SHAP Waterfall — Individual Company Prediction\n{model_name} | Sample #{sample_idx}",
                     fontsize=12, fontweight="bold", color=ACCENT)
        ax.set_xlabel("SHAP Value (contribution to distress prediction)")
        ax.set_facecolor("#F8F9FA")

        from matplotlib.patches import Patch
        legend_elems = [Patch(facecolor=DIST_COLOR, label="Increases distress risk"),
                        Patch(facecolor=HEALTH_COLOR, label="Decreases distress risk")]
        ax.legend(handles=legend_elems, fontsize=9)

        plt.tight_layout()
        plt.savefig(OUT / f"shap_waterfall_sample{sample_idx}.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"✓ Saved: shap_waterfall_sample{sample_idx}.png")
    except Exception as e:
        print(f"Waterfall plot skipped: {e}")


# ─────────────────────────────────────────────
# 5. SHAP DEPENDENCE PLOTS
# ─────────────────────────────────────────────
def plot_shap_dependence(shap_values, X_proc, feature_names, top_n=4):
    """Dependence plots for top-N most important features."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_abs)[-top_n:]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("SHAP Dependence Plots — Top 4 Features",
                 fontsize=14, fontweight="bold", color=ACCENT)

    for ax, idx in zip(axes.flatten(), top_idx):
        feat_name = feature_names[idx]
        x_vals = X_proc[:, idx]
        shap_vals = shap_values[:, idx]

        sc = ax.scatter(x_vals, shap_vals, c=shap_vals, cmap="RdBu_r",
                        alpha=0.5, s=15, edgecolors="none")
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(feat_name.replace("_", " ").title(), fontsize=10)
        ax.set_xlabel(feat_name)
        ax.set_ylabel("SHAP Value")
        ax.set_facecolor("#F8F9FA")
        plt.colorbar(sc, ax=ax, shrink=0.8)

    plt.tight_layout()
    plt.savefig(OUT / "shap_dependence_plots.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ Saved: shap_dependence_plots.png")


# ─────────────────────────────────────────────
# 6. CLASSICAL vs ML FEATURE COMPARISON
# ─────────────────────────────────────────────
def plot_classical_vs_ml_features(feat_imp):
    """Compare which features ML finds important vs classical theory."""
    classical_groups = {
        "Profitability": ["roa", "roe", "profit_margin", "ebit_ta", "re_ta"],
        "Leverage": ["debt_to_equity", "leverage", "mve_tl"],
        "Liquidity": ["current_ratio", "wc_ta", "ocf_ratio"],
        "Efficiency": ["sales_ta", "interest_coverage"],
        "Market": ["stock_return", "stock_volatility", "price_to_book", "volume_change"],
        "Macro": ["vix", "hy_spread", "treasury_10y", "oil_price", "gdp_growth", "unemployment"],
    }

    group_importance = {}
    for group, feats in classical_groups.items():
        matched = [f for f in feats if f in feat_imp.index]
        group_importance[group] = feat_imp[matched].sum() if matched else 0

    group_df = pd.Series(group_importance).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    palette = ["#2E86AB", "#27AE60", "#E84855", "#F39C12", "#8E44AD", "#1ABC9C"]
    bars = ax.barh(group_df.index, group_df.values,
                   color=palette[:len(group_df)], edgecolor="white", alpha=0.88)
    for bar, val in zip(bars, group_df.values):
        ax.text(bar.get_width() + 0.0002, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9, fontweight="bold")
    ax.set_title("Aggregated SHAP Importance by Feature Category\n(Classical Theory vs ML-Discovered Drivers)",
                 fontsize=12, fontweight="bold", color=ACCENT)
    ax.set_xlabel("Total Mean |SHAP Value|")
    ax.set_facecolor("#F8F9FA")
    plt.tight_layout()
    plt.savefig(OUT / "shap_category_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ Saved: shap_category_importance.png")


# ─────────────────────────────────────────────
# 7. RUN ALL INTERPRETABILITY
# ─────────────────────────────────────────────
def run_interpretability(best_model, X_test, feature_names, model_name="XGBoost"):
    print(f"\n{'='*50}")
    print("SHAP INTERPRETABILITY ANALYSIS")
    print(f"{'='*50}")

    shap_values, X_proc, explainer = compute_shap_values(best_model, X_test, feature_names)
    feat_imp = plot_shap_summary(shap_values, X_proc, feature_names, model_name)
    plot_shap_beeswarm(shap_values, X_proc, feature_names, model_name)
    plot_shap_waterfall(shap_values, X_proc, feature_names, explainer,
                        sample_idx=0, model_name=model_name)
    plot_shap_dependence(shap_values, X_proc, feature_names)
    plot_classical_vs_ml_features(feat_imp)

    print(f"\n✅ SHAP analysis complete. Plots saved to: {OUT.resolve()}")
    return shap_values, feat_imp


if __name__ == "__main__":
    from data_loader import load_data
    from preprocessing import engineer_features, get_feature_cols, time_aware_split, prepare_xy
    from models import load_models

    df = load_data(force_synthetic=True)
    df = engineer_features(df)
    feature_cols = get_feature_cols(df)
    train, test = time_aware_split(df)
    X_train, y_train, X_test, y_test = prepare_xy(train, test, feature_cols)
    models = load_models()
    if models:
        best_name = list(models.keys())[0]
        run_interpretability(models[best_name], X_test, feature_cols, model_name=best_name)
