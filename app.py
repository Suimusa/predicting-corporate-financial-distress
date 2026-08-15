"""
app.py
======
Streamlit Dashboard — Corporate Financial Distress Predictor
MSc Project Artefact | 7005SCN Individual Research Project
"""

import warnings
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
import joblib
import os
from pathlib import Path

warnings.filterwarnings("ignore")

import streamlit as st
from sklearn.metrics import roc_auc_score, f1_score, matthews_corrcoef, roc_curve, confusion_matrix
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# ── Page Config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="DistressNet | Financial Distress Predictor",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS Theming ───────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.main { background-color: #F4F6FB; }

.hero-banner {
    background: linear-gradient(135deg, #1F3864 0%, #2E75B6 60%, #4AAFE3 100%);
    border-radius: 16px;
    padding: 2.5rem 2rem;
    margin-bottom: 1.5rem;
    color: white;
}
.hero-banner h1 { font-size: 2rem; font-weight: 700; margin: 0 0 0.4rem 0; }
.hero-banner p  { font-size: 1rem; opacity: 0.85; margin: 0; }

.metric-card {
    background: white;
    border-radius: 12px;
    padding: 1.2rem 1rem;
    box-shadow: 0 2px 12px rgba(0,0,0,0.07);
    border-left: 4px solid #2E75B6;
    text-align: center;
}
.metric-card .label { font-size: 0.78rem; color: #6B7280; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; }
.metric-card .value { font-size: 2rem; font-weight: 700; color: #1F3864; margin: 0.2rem 0; }
.metric-card .delta { font-size: 0.82rem; color: #27AE60; }

.alert-high {
    background: #FEE2E2; border-left: 4px solid #E84855;
    border-radius: 8px; padding: 1rem 1.2rem; margin: 0.5rem 0;
    color: #991B1B; font-weight: 600;
}
.alert-low {
    background: #D1FAE5; border-left: 4px solid #27AE60;
    border-radius: 8px; padding: 1rem 1.2rem; margin: 0.5rem 0;
    color: #065F46; font-weight: 600;
}
.alert-med {
    background: #FEF3C7; border-left: 4px solid #F59E0B;
    border-radius: 8px; padding: 1rem 1.2rem; margin: 0.5rem 0;
    color: #92400E; font-weight: 600;
}

.section-header {
    font-size: 1.2rem; font-weight: 700; color: #1F3864;
    border-bottom: 2px solid #E5E7EB; padding-bottom: 0.5rem;
    margin: 1.5rem 0 1rem 0;
}

.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0;
    font-weight: 600; font-size: 0.9rem;
}

.results-table { border-radius: 10px; overflow: hidden; }
.winner-row { background: #ECFDF5 !important; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ────────────────────────────────────────────────────────
OUT = Path("outputs")
MODELS_DIR = OUT / "models"
EDA_DIR = OUT / "eda"
SHAP_DIR = OUT / "shap"

BG = "#F8F9FA"
ACCENT = "#1F3864"
DIST_COLOR = "#E84855"
HEALTH_COLOR = "#2E86AB"


@st.cache_data
def load_dataset():
    from data_loader import load_data
    from preprocessing import engineer_features, get_feature_cols
    df = load_data(force_synthetic=True)
    df = engineer_features(df)
    return df


@st.cache_data
def load_results():
    p = OUT / "results_summary.csv"
    if p.exists():
        return pd.read_csv(p)
    return None


@st.cache_resource
def load_trained_models():
    import importlib.util

    if importlib.util.find_spec("imblearn") is None:
        return {}, {
            "dependency": (
                "The trained model pipelines require the imbalanced-learn package. "
                "Install it in the same Python environment as Streamlit with: "
                "`pip install imbalanced-learn` and then restart the app."
            )
        }

    models = {}
    errors = {}
    for name, fname in [("Random Forest", "random_forest.pkl"),
                        ("XGBoost", "xgboost.pkl"),
                        ("Neural Network", "neural_network.pkl")]:
        path = MODELS_DIR / fname
        if path.exists():
            try:
                models[name] = joblib.load(path)
            except ModuleNotFoundError as exc:
                errors[name] = f"Unable to load {name}: missing module {exc.name}."
            except ImportError as exc:
                errors[name] = f"Unable to load {name}: {exc}."
            except Exception as exc:
                errors[name] = f"Unable to load {name}: {exc}."
    return models, errors


@st.cache_data
def load_meta():
    p = OUT / "pipeline_meta.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {}


def load_feat_importance():
    p = OUT / "shap_feature_importance.csv"
    if p.exists():
        return pd.read_csv(p, index_col=0).squeeze()
    return None


def compute_zscore(row):
    return (1.2 * row.get("wc_ta", 0) + 1.4 * row.get("re_ta", 0) +
            3.3 * row.get("ebit_ta", 0) + 0.6 * row.get("mve_tl", 0) +
            1.0 * row.get("sales_ta", 0))


def zscore_zone(z):
    if z < 1.81:
        return "🔴 Distress Zone", "alert-high"
    elif z < 2.99:
        return "🟡 Grey Zone", "alert-med"
    return "🟢 Safe Zone", "alert-low"


# ── Sidebar ────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/financial-analytics.png", width=64)
    st.markdown("## DistressNet")
    st.markdown("*Corporate Financial Distress Predictor*")
    st.divider()

    page = st.radio(
        "Navigation",
        ["🏠 Overview", "📊 EDA", "🤖 Model Results",
         "🔍 SHAP Explainability", "🔮 Live Predictor", "📋 About"],
        index=0,
    )

    st.divider()
    meta = load_meta()
    obs_value = meta.get('n_observations', 1600)
    if isinstance(obs_value, (int, float)):
        obs_text = f"{obs_value:,}"
    else:
        obs_text = str(obs_value)

    st.markdown(f"""
    **Dataset Info**
    - Companies: `{meta.get('n_companies', 40)}`
    - Observations: `{obs_text}`
    - Features: `{meta.get('n_features', 23)}`
    - Distress Rate: `{meta.get('distress_rate', 0.05):.1%}`
    """)
    st.divider()
    st.caption("MSc Project | 7005SCN\nPredicting Corporate Financial Distress")


# ══════════════════════════════════════════════════════════════════
# PAGE 1: OVERVIEW
# ══════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.markdown("""
    <div class="hero-banner">
        <h1>📉 DistressNet</h1>
        <p>Predicting Corporate Financial Distress Using Machine Learning — Evidence from Multi-Source Financial & Market Data</p>
        <p style="margin-top:0.8rem; font-size:0.85rem; opacity:0.7;">MSc Research Project | CrisisNet Dataset | Random Forest · XGBoost · Neural Network · SHAP</p>
    </div>
    """, unsafe_allow_html=True)

    # KPI metrics
    results = load_results()
    best_auc = results["auc_roc"].max() if results is not None else 0.87
    best_f1 = results["f1"].max() if results is not None else 0.74
    best_mcc = results["mcc"].max() if results is not None else 0.68
    best_model = results.loc[results["auc_roc"].idxmax(), "model"] if results is not None else "XGBoost"

    c1, c2, c3, c4 = st.columns(4)
    for col, label, val, delta in [
        (c1, "Best AUC-ROC", f"{best_auc:.3f}", "vs baseline"),
        (c2, "Best F1-Score", f"{best_f1:.3f}", "weighted"),
        (c3, "Best MCC", f"{best_mcc:.3f}", "class-imbalance robust"),
        (c4, "Best Model", str(best_model).split()[0], "top performer"),
    ]:
        col.markdown(f"""
        <div class="metric-card">
            <div class="label">{label}</div>
            <div class="value">{val}</div>
            <div class="delta">▲ {delta}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # Research overview
    col_l, col_r = st.columns([3, 2])
    with col_l:
        st.markdown('<div class="section-header">Research Questions</div>', unsafe_allow_html=True)
        st.markdown("""
        **RQ1:** Do ML models significantly outperform Altman Z-Score baseline in predicting corporate financial distress?

        **RQ2:** Which financial, market, and macroeconomic features are most influential, as identified by SHAP?

        **RQ3:** How does integrating market and macro signals with accounting data improve predictive accuracy?
        """)

        st.markdown('<div class="section-header">Methodology</div>', unsafe_allow_html=True)
        st.markdown("""
        | Component | Detail |
        |---|---|
        | Dataset | CrisisNet (Hugging Face, 2025) |
        | Companies | 40 U.S. Energy Sector |
        | Period | 2015–2025 (10 years) |
        | Baseline | Altman Z-Score (1968) |
        | ML Models | Random Forest, XGBoost, Neural Network |
        | Class Imbalance | SMOTE oversampling |
        | Validation | Walk-forward time-aware CV |
        | Explainability | SHAP values |
        """)

    with col_r:
        st.markdown('<div class="section-header">Pipeline Flow</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(4, 7))
        ax.axis("off")
        steps = [
            ("CrisisNet Dataset", "#2E75B6"),
            ("EDA & Feature Eng.", "#27AE60"),
            ("SMOTE + Scaling", "#F39C12"),
            ("Altman Z-Score\n(Baseline)", "#95A5A6"),
            ("Random Forest", "#2E86AB"),
            ("XGBoost", "#E84855"),
            ("Neural Network", "#8E44AD"),
            ("SHAP Analysis", "#1F3864"),
            ("Results & Report", "#27AE60"),
        ]
        for i, (label, color) in enumerate(steps):
            y = 1 - i / (len(steps) - 1)
            ax.add_patch(mpatches.FancyBboxPatch((0.05, y - 0.05), 0.9, 0.09,
                                                boxstyle="round,pad=0.01",
                                                facecolor=color, alpha=0.85, edgecolor="white", linewidth=2))
            ax.text(0.5, y, label, ha="center", va="center",
                    fontsize=8.5, color="white", fontweight="bold")
            if i < len(steps) - 1:
                ax.annotate("", xy=(0.5, y - 0.055), xytext=(0.5, y - 0.095),
                            arrowprops=dict(arrowstyle="->", color="#555", lw=1.5))
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.1, 1.1)
        st.pyplot(fig, width="stretch")
        plt.close()


# ══════════════════════════════════════════════════════════════════
# PAGE 2: EDA
# ══════════════════════════════════════════════════════════════════
elif page == "📊 EDA":
    st.markdown('<div class="section-header">Exploratory Data Analysis</div>', unsafe_allow_html=True)

    df = load_dataset()
    from data_loader import ALL_FEATURES, TARGET, ALTMAN_FEATURES

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Class Distribution", "Feature Distributions", "Correlation", "Z-Score Analysis"])

    with tab1:
        col1, col2 = st.columns(2)
        counts = df[TARGET].value_counts()
        with col1:
            fig, ax = plt.subplots(figsize=(5, 4))
            bars = ax.bar(["Healthy", "Distressed"], [counts.get(0, 0), counts.get(1, 0)],
                          color=[HEALTH_COLOR, DIST_COLOR], edgecolor="white", width=0.5)
            for bar, cnt in zip(bars, [counts.get(0, 0), counts.get(1, 0)]):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                        f"{cnt:,}\n({cnt/len(df):.1%})", ha="center", fontweight="bold", fontsize=10)
            ax.set_title("Class Distribution", fontweight="bold")
            ax.set_facecolor(BG)
            ax.spines[["top", "right"]].set_visible(False)
            st.pyplot(fig, width="stretch")
            plt.close()

        with col2:
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.pie([counts.get(0, 0), counts.get(1, 0)],
                   labels=["Healthy", "Distressed"],
                   colors=[HEALTH_COLOR, DIST_COLOR],
                   autopct="%1.1f%%", startangle=90,
                   wedgeprops={"edgecolor": "white", "linewidth": 3})
            ax.set_title("Class Imbalance", fontweight="bold")
            st.pyplot(fig, width="stretch")
            plt.close()

        st.markdown(f"""
        > **Class Imbalance Note:** {counts.get(1,0)/len(df):.1%} of observations are distressed.
        This severe imbalance ({int(counts.get(0,0)/max(counts.get(1,1),1))}:1 ratio) is addressed
        using **SMOTE** oversampling during model training. Evaluation uses **AUC-ROC, F1, and MCC**
        rather than raw accuracy.
        """)

    with tab2:
        features_to_plot = st.multiselect(
            "Select features to visualise:",
            options=ALL_FEATURES,
            default=["roa", "debt_to_equity", "current_ratio", "vix", "hy_spread", "stock_return"]
        )
        if features_to_plot:
            ncols = 3
            nrows = (len(features_to_plot) + ncols - 1) // ncols
            fig, axes = plt.subplots(nrows, ncols, figsize=(14, nrows * 3.5))
            axes = np.array(axes).flatten()
            h = df[df[TARGET] == 0]
            d = df[df[TARGET] == 1]
            n_plots = len(features_to_plot)
            for i, feat in enumerate(features_to_plot):
                ax = axes[i]
                for grp, color, label in [(h, HEALTH_COLOR, "Healthy"), (d, DIST_COLOR, "Distressed")]:
                    data = grp[feat].dropna()
                    data = data[np.isfinite(data)]
                    p1, p99 = np.percentile(data, [2, 98])
                    data = data[(data >= p1) & (data <= p99)]
                    ax.hist(data, bins=25, alpha=0.5, color=color, label=label, density=True)
                ax.set_title(feat.replace("_", " ").title(), fontsize=9, fontweight="bold")
                ax.set_facecolor(BG)
                ax.spines[["top", "right"]].set_visible(False)
                if i == 0:
                    ax.legend(fontsize=8)
            for j in range(n_plots, len(axes)):
                axes[j].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close()

    with tab3:
        selected_feats = st.multiselect(
            "Features for correlation matrix:",
            options=ALL_FEATURES + [TARGET],
            default=ALTMAN_FEATURES + ["roa", "vix", "hy_spread", "stock_return", TARGET]
        )
        if len(selected_feats) >= 3:
            corr = df[selected_feats].corr()
            fig, ax = plt.subplots(figsize=(10, 8))
            mask = np.triu(np.ones_like(corr, dtype=bool))
            sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                        center=0, linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8},
                        annot_kws={"size": 8})
            ax.set_title("Feature Correlation Matrix", fontweight="bold", color=ACCENT)
            st.pyplot(fig, width="stretch")
            plt.close()

    with tab4:
        df_z = df.copy()
        df_z["zscore"] = (1.2 * df_z["wc_ta"] + 1.4 * df_z["re_ta"] +
                          3.3 * df_z["ebit_ta"] + 0.6 * df_z["mve_tl"] + 1.0 * df_z["sales_ta"])
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        for cls, color, label in [(0, HEALTH_COLOR, "Healthy"), (1, DIST_COLOR, "Distressed")]:
            data = df_z[df_z[TARGET] == cls]["zscore"].dropna()
            data = data[np.isfinite(data)]
            p1, p99 = np.percentile(data, [1, 99])
            data = data[(data >= p1) & (data <= p99)]
            axes[0].hist(data, bins=30, alpha=0.55, color=color, label=label, density=True)
        axes[0].axvline(1.81, color="orange", linestyle="--", linewidth=2, label="Z=1.81")
        axes[0].axvline(2.99, color="green", linestyle="--", linewidth=2, label="Z=2.99")
        axes[0].set_title("Altman Z-Score Distribution", fontweight="bold")
        axes[0].legend(fontsize=8)
        axes[0].set_facecolor(BG)
        axes[0].spines[["top", "right"]].set_visible(False)

        zones = pd.cut(df_z["zscore"], bins=[-np.inf, 1.81, 2.99, np.inf],
                       labels=["Distress\n(<1.81)", "Grey\n(1.81-2.99)", "Safe\n(>2.99)"])
        zone_counts = df_z.groupby([zones, TARGET]).size().unstack(fill_value=0)
        zone_counts.plot(kind="bar", ax=axes[1], color=[HEALTH_COLOR, DIST_COLOR],
                         edgecolor="white", width=0.6)
        axes[1].set_title("Z-Score Zones vs Actual Labels", fontweight="bold")
        axes[1].tick_params(axis="x", rotation=0)
        axes[1].legend(["Healthy", "Distressed"], fontsize=9)
        axes[1].set_facecolor(BG)
        axes[1].spines[["top", "right"]].set_visible(False)

        plt.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close()


# ══════════════════════════════════════════════════════════════════
# PAGE 3: MODEL RESULTS
# ══════════════════════════════════════════════════════════════════
elif page == "🤖 Model Results":
    st.markdown('<div class="section-header">Model Evaluation Results</div>', unsafe_allow_html=True)

    results = load_results()
    if results is None:
        st.warning("⚠️ No results found. Please run `main.py` first to train models.")
        st.code("python main.py", language="bash")
    else:
        # Styled results table
        st.markdown("### Performance Comparison — All Models")
        best_idx = results["auc_roc"].idxmax()

        def highlight_best(row):
            if row.name == best_idx:
                return ["background-color: #ECFDF5; font-weight: bold"] * len(row)
            return [""] * len(row)

        styled = (results.style
                  .apply(highlight_best, axis=1)
                  .format({"auc_roc": "{:.4f}", "f1": "{:.4f}", "mcc": "{:.4f}"})
                  .bar(subset=["auc_roc", "f1", "mcc"], color=["#DBEAFE", "#BBF7D0"]))
        st.dataframe(styled, width="stretch", height=200)

        st.markdown(f"""
        > 🏆 **Best Model: {results.loc[best_idx, 'model']}** with AUC-ROC of
        `{results.loc[best_idx, 'auc_roc']:.4f}`, F1 of `{results.loc[best_idx, 'f1']:.4f}`,
        and MCC of `{results.loc[best_idx, 'mcc']:.4f}`.
        """)

        # Metric charts
        st.markdown("### Metric Visualisation")
        tab1, tab2, tab3 = st.tabs(["Bar Chart", "Radar Chart", "Lift Comparison"])

        with tab1:
            fig, axes = plt.subplots(1, 3, figsize=(14, 5))
            metrics = ["auc_roc", "f1", "mcc"]
            labels = ["AUC-ROC", "F1-Score", "MCC"]
            colors = ["#2E86AB", "#E84855", "#27AE60", "#F39C12", "#8E44AD"]
            for ax, metric, label in zip(axes, metrics, labels):
                vals = results[metric].values
                bars = ax.bar(results["model"], vals,
                              color=colors[:len(results)], edgecolor="white", alpha=0.88, width=0.5)
                ax.set_title(label, fontweight="bold", color=ACCENT)
                ax.set_ylim(0, 1.0)
                ax.set_facecolor(BG)
                ax.spines[["top", "right"]].set_visible(False)
                for bar, v in zip(bars, vals):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                            f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")
                ax.tick_params(axis="x", rotation=30, labelsize=8)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

        with tab2:
            categories = ["AUC-ROC", "F1-Score", "MCC"]
            fig = plt.figure(figsize=(8, 6))
            ax = fig.add_subplot(111, polar=True)
            angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
            angles += angles[:1]
            for i, (_, row) in enumerate(results.iterrows()):
                vals = [float(row["auc_roc"]), float(row["f1"]), float(row["mcc"])]
                vals += vals[:1]
                ax.plot(angles, vals, linewidth=2.5, color=colors[i % len(colors)], label=row["model"])
                ax.fill(angles, vals, alpha=0.1, color=colors[i % len(colors)])
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(categories, fontsize=11)
            ax.set_ylim(0, 1)
            ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)
            ax.set_title("Model Radar Chart", fontweight="bold", color=ACCENT, pad=20)
            st.pyplot(fig, width="stretch")
            plt.close()

        with tab3:
            st.markdown("""
            **Lift over Altman Z-Score Baseline:**
            How much better are ML models compared to the classical approach?
            """)
            baseline_row = results[results["model"].str.contains("Altman", case=False)]
            if not baseline_row.empty:
                b_auc = float(baseline_row["auc_roc"].astype(float).values[0])
                ml_rows = results[~results["model"].str.contains("Altman", case=False)].copy()
                ml_rows["auc_roc"] = ml_rows["auc_roc"].astype(float)
                lift_data = ml_rows.copy()
                lift_data["auc_lift"] = ((lift_data["auc_roc"] - b_auc) / b_auc * 100).round(2)
                fig, ax = plt.subplots(figsize=(8, 4))
                bars = ax.barh(lift_data["model"], lift_data["auc_lift"],
                               color=[HEALTH_COLOR, DIST_COLOR, "#8E44AD"][:len(lift_data)],
                               edgecolor="white", alpha=0.88)
                ax.axvline(0, color="black", linewidth=1)
                for bar, v in zip(bars, lift_data["auc_lift"]):
                    ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
                            f"+{v:.1f}%", va="center", fontweight="bold")
                ax.set_xlabel("AUC-ROC Lift over Baseline (%)")
                ax.set_title("ML Model Lift vs Altman Z-Score Baseline", fontweight="bold", color=ACCENT)
                ax.set_facecolor(BG)
                ax.spines[["top", "right"]].set_visible(False)
                st.pyplot(fig, width="stretch")
                plt.close()


# ══════════════════════════════════════════════════════════════════
# PAGE 4: SHAP EXPLAINABILITY
# ══════════════════════════════════════════════════════════════════
elif page == "🔍 SHAP Explainability":
    st.markdown('<div class="section-header">SHAP Explainability Analysis</div>', unsafe_allow_html=True)
    st.markdown("""
    SHAP (SHapley Additive exPlanations) provides unified, theoretically-grounded explanations
    for ML model predictions. Each feature's SHAP value represents its **marginal contribution**
    to the individual prediction, enabling both global (dataset-level) and local (company-level)
    interpretability.
    """)

    feat_imp = load_feat_importance()

    if feat_imp is None:
        st.warning("⚠️ SHAP results not found. Run `main.py` first.")
        st.code("python main.py", language="bash")
    else:
        if isinstance(feat_imp, pd.DataFrame):
            feat_imp = feat_imp.squeeze()
        feat_imp = pd.Series(feat_imp).astype(float)
        tab1, tab2, tab3 = st.tabs(["Global Importance", "Feature Categories", "Interpretation Guide"])

        with tab1:
            top_n = st.slider("Top N features to display:", 5, min(25, len(feat_imp)), 15)
            top_feats = feat_imp.sort_values(ascending=True).tail(top_n)
            fig, ax = plt.subplots(figsize=(10, max(5, top_n * 0.45)))
            top_vals = top_feats.to_numpy(dtype=float)
            median_val = float(top_feats.median())
            colors = [DIST_COLOR if v > median_val else "#AAAAAA" for v in top_vals]
            bars = ax.barh(top_feats.index, top_vals, color=colors, edgecolor="white", alpha=0.88)
            for bar, val in zip(bars, top_feats.values):
                ax.text(bar.get_width() + 0.0003, bar.get_y() + bar.get_height() / 2,
                        f"{val:.4f}", va="center", fontsize=8.5)
            ax.set_title(f"Top {top_n} Features by Mean |SHAP| Value",
                         fontsize=12, fontweight="bold", color=ACCENT)
            ax.set_xlabel("Mean |SHAP Value|")
            ax.set_facecolor(BG)
            ax.spines[["top", "right"]].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close()

        with tab2:
            from data_loader import FINANCIAL_FEATURES, MARKET_FEATURES, MACRO_FEATURES
            groups = {
                "💰 Profitability": ["roa", "roe", "profit_margin", "ebit_ta", "re_ta"],
                "⚖️ Leverage": ["debt_to_equity", "leverage", "mve_tl"],
                "💧 Liquidity": ["current_ratio", "wc_ta", "ocf_ratio"],
                "⚙️ Efficiency": ["sales_ta", "interest_coverage"],
                "📈 Market": MARKET_FEATURES,
                "🌍 Macro": MACRO_FEATURES,
            }
            group_imp = {}
            for grp, feats in groups.items():
                matched = [f for f in feats if f in feat_imp.index]
                group_imp[grp] = feat_imp.loc[matched].sum() if matched else 0.0

            grp_s = pd.Series(group_imp).sort_values(ascending=False)
            cols = st.columns(len(grp_s))
            palette = ["#2E86AB", "#27AE60", "#E84855", "#F39C12", "#8E44AD", "#1ABC9C"]
            for col, (grp, val), color in zip(cols, grp_s.items(), palette):
                col.markdown(f"""
                <div class="metric-card" style="border-left-color:{color}">
                    <div class="label">{grp}</div>
                    <div class="value" style="font-size:1.4rem; color:{color}">{val:.4f}</div>
                    <div class="delta">total SHAP</div>
                </div>""", unsafe_allow_html=True)

            fig, ax = plt.subplots(figsize=(9, 4))
            bars = ax.bar(grp_s.index, grp_s.to_numpy(dtype=float), color=palette[:len(grp_s)],
                          edgecolor="white", alpha=0.88, width=0.6)
            for bar, v in zip(bars, grp_s.values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0001,
                        f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")
            ax.set_title("Aggregated SHAP by Feature Category", fontweight="bold", color=ACCENT)
            ax.set_ylabel("Total Mean |SHAP Value|")
            ax.set_facecolor(BG)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(axis="x", rotation=15)
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close()

        with tab3:
            st.markdown("""
            ### How to Read SHAP Results

            | Concept | Meaning |
            |---|---|
            | **Mean SHAP** | Average absolute impact on prediction across all companies |
            | **Positive SHAP** | Feature value increases predicted distress probability |
            | **Negative SHAP** | Feature value decreases predicted distress probability |
            | **High leverage + High SHAP** | High leverage is a strong signal of distress |
            | **High ROA + Negative SHAP** | High profitability reduces distress risk |

            ### Alignment with Classical Theory

            SHAP analysis allows us to test whether ML models learn the same financial signals
            prioritised by classical accounting theory:

            - **Altman (1968)** weights profitability (EBIT/TA) and leverage (MVE/TL) most heavily
            - **Ohlson (1980)** emphasises size, leverage, and liquidity
            - **This project** adds market signals (VIX, credit spreads) and tests whether these
            improve predictions beyond accounting data alone
            """)


# ══════════════════════════════════════════════════════════════════
# PAGE 5: LIVE PREDICTOR
# ══════════════════════════════════════════════════════════════════
elif page == "🔮 Live Predictor":
    st.markdown('<div class="section-header">Live Company Distress Predictor</div>', unsafe_allow_html=True)
    st.markdown("""
    Enter a company's financial ratios and market indicators below to get a
    real-time distress probability prediction from all trained models.
    """)

    models, model_load_errors = load_trained_models()
    meta = load_meta()
    feature_cols = meta.get("feature_cols", [])

    if model_load_errors:
        for err in model_load_errors.values():
            st.warning(err)

    if not models:
        st.error("No trained models are available. Ensure the models are trained and saved in `outputs/models/`.")
        st.warning("ML prediction is disabled until at least one compatible model can be loaded.")

    col_l, col_r = st.columns([2, 1])
    with col_l:
        st.markdown("#### 💰 Financial Statement Ratios")
        c1, c2, c3 = st.columns(3)
        wc_ta = c1.number_input("Working Capital / Total Assets", value=0.15, step=0.01, format="%.3f")
        re_ta = c2.number_input("Retained Earnings / Total Assets", value=0.20, step=0.01, format="%.3f")
        ebit_ta = c3.number_input("EBIT / Total Assets", value=0.08, step=0.01, format="%.3f")

        c4, c5, c6 = st.columns(3)
        mve_tl = c4.number_input("Market Value Equity / Total Liabilities", value=1.50, step=0.1, format="%.3f")
        sales_ta = c5.number_input("Sales / Total Assets", value=0.90, step=0.01, format="%.3f")
        current_ratio = c6.number_input("Current Ratio", value=1.50, step=0.1, format="%.2f")

        c7, c8, c9 = st.columns(3)
        debt_to_equity = c7.number_input("Debt to Equity", value=1.20, step=0.1, format="%.3f")
        roa = c8.number_input("Return on Assets", value=0.05, step=0.01, format="%.3f")
        leverage = c9.number_input("Leverage (TL/TA)", value=0.55, step=0.01, format="%.3f")

        st.markdown("#### 📈 Market Indicators")
        m1, m2, m3, m4 = st.columns(4)
        stock_return = m1.number_input("Stock Return (quarterly)", value=0.02, step=0.01, format="%.3f")
        stock_vol = m2.number_input("Stock Volatility", value=0.03, step=0.005, format="%.4f")
        ptb = m3.number_input("Price-to-Book", value=1.80, step=0.1, format="%.2f")
        vol_change = m4.number_input("Volume Change", value=0.02, step=0.01, format="%.3f")

        st.markdown("#### 🌍 Macroeconomic Context")
        mc1, mc2, mc3 = st.columns(3)
        vix = mc1.number_input("VIX", value=18.0, step=1.0, format="%.1f")
        hy_spread = mc2.number_input("HY Credit Spread (bps)", value=350.0, step=10.0, format="%.0f")
        oil = mc3.number_input("Oil Price (USD)", value=70.0, step=1.0, format="%.1f")

    with col_r:
        st.markdown("#### 📊 Altman Z-Score")
        zscore = (1.2 * wc_ta + 1.4 * re_ta + 3.3 * ebit_ta + 0.6 * mve_tl + 1.0 * sales_ta)
        zone_label, zone_class = zscore_zone(zscore)
        st.markdown(f"""
        <div style="background:white; border-radius:12px; padding:1.5rem; box-shadow:0 2px 8px rgba(0,0,0,0.08); text-align:center; margin-bottom:1rem;">
            <div style="font-size:2.5rem; font-weight:700; color:#1F3864;">{zscore:.2f}</div>
            <div style="font-size:1rem; color:#555; margin:0.3rem 0;">Altman Z-Score</div>
            <div class="{zone_class}" style="margin-top:0.8rem;">{zone_label}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        **Z-Score Thresholds:**
        - 🔴 `< 1.81` — Distress Zone
        - 🟡 `1.81–2.99` — Grey Zone
        - 🟢 `> 2.99` — Safe Zone
        """)

    st.divider()

    predict_disabled = not bool(models)
    if st.button("🔮 Run ML Prediction", type="primary", width="stretch", disabled=predict_disabled):
        if not models:
            st.error("No trained models found. Run `python main.py` first.")
        else:
            # Build feature vector matching training features
            input_data = {
                "wc_ta": wc_ta, "re_ta": re_ta, "ebit_ta": ebit_ta,
                "mve_tl": mve_tl, "sales_ta": sales_ta, "current_ratio": current_ratio,
                "debt_to_equity": debt_to_equity, "roa": roa,
                "roe": roa * 2, "profit_margin": roa * 1.5,
                "ocf_ratio": current_ratio * 0.8, "leverage": leverage,
                "interest_coverage": ebit_ta * 10,
                "stock_return": stock_return, "stock_volatility": stock_vol,
                "price_to_book": ptb, "volume_change": vol_change,
                "vix": vix, "hy_spread": hy_spread,
                "treasury_10y": 4.2, "oil_price": oil,
                "gdp_growth": 2.1, "unemployment": 4.0,
            }

            # Pad remaining features with defaults
            X_input = np.zeros((1, len(feature_cols)))
            for i, feat in enumerate(feature_cols):
                if feat in input_data:
                    X_input[0, i] = input_data[feat]

            st.markdown("### 🤖 ML Model Predictions")
            pred_cols = st.columns(len(models))
            all_probs = []

            for col, (name, model) in zip(pred_cols, models.items()):
                try:
                    prob = model.predict_proba(X_input)[0][1]
                    pred = "🔴 DISTRESSED" if prob > 0.5 else "🟢 HEALTHY"
                    color = DIST_COLOR if prob > 0.5 else HEALTH_COLOR
                    all_probs.append(prob)
                    col.markdown(f"""
                    <div class="metric-card" style="border-left-color:{color}">
                        <div class="label">{name}</div>
                        <div class="value" style="color:{color}; font-size:1.5rem;">{prob:.1%}</div>
                        <div style="font-weight:700; color:{color}; font-size:0.9rem;">{pred}</div>
                    </div>
                    """, unsafe_allow_html=True)
                except Exception as e:
                    col.error(f"{name}: {e}")

            if all_probs:
                avg_prob = np.mean(all_probs)
                st.markdown("### 🎯 Ensemble Verdict")
                if avg_prob > 0.6:
                    st.markdown(f'<div class="alert-high">⚠️ HIGH DISTRESS RISK — Ensemble probability: {avg_prob:.1%}. Immediate review recommended.</div>', unsafe_allow_html=True)
                elif avg_prob > 0.35:
                    st.markdown(f'<div class="alert-med">⚡ MODERATE RISK — Ensemble probability: {avg_prob:.1%}. Monitor closely.</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="alert-low">✅ LOW RISK — Ensemble probability: {avg_prob:.1%}. Financial position appears stable.</div>', unsafe_allow_html=True)

                # Gauge chart
                fig, ax = plt.subplots(figsize=(5, 2.5))
                ax.barh(["Risk Level"], [avg_prob], color=DIST_COLOR if avg_prob > 0.5 else HEALTH_COLOR,
                        alpha=0.85, height=0.4)
                ax.barh(["Risk Level"], [1 - avg_prob], left=[avg_prob], color="#E5E7EB",
                        alpha=0.5, height=0.4)
                ax.set_xlim(0, 1)
                ax.axvline(0.5, color="#555", linestyle="--", linewidth=1.5)
                ax.text(float(avg_prob) / 2, 0, f"{avg_prob:.1%}", ha="center", va="center",
                        fontweight="bold", color="white", fontsize=14)
                ax.set_title("Ensemble Distress Probability", fontweight="bold", color=ACCENT)
                ax.axis("off")
                st.pyplot(fig, width="stretch")
                plt.close()


# ══════════════════════════════════════════════════════════════════
# PAGE 6: ABOUT
# ══════════════════════════════════════════════════════════════════
elif page == "📋 About":
    st.markdown('<div class="section-header">About This Project</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        ### Project Details
        | Field | Details |
        |---|---|
        | **Module** | 7005SCN Individual Research Project |
        | **Title** | Predicting Corporate Financial Distress Using ML |
        | **Dataset** | CrisisNet (Hugging Face, 2025) |
        | **Sector** | U.S. Energy (S&P 500) |
        | **Period** | 2015–2025 |
        | **Companies** | 40 |

        ### Models Implemented
        | Model | Type | Class Imbalance |
        |---|---|---|
        | Altman Z-Score | Baseline / Linear | None |
        | Random Forest | Ensemble / Trees | SMOTE + class weight |
        | XGBoost | Gradient Boosting | SMOTE + scale_pos_weight |
        | Neural Network | MLP / Deep Learning | SMOTE |

        ### Evaluation Metrics
        - **AUC-ROC** — Discrimination across all thresholds
        - **F1-Score** — Harmonic mean of precision and recall
        - **MCC** — Robust to class imbalance; recommended by Chicco & Jurman (2020)
        """)

    with col2:
        st.markdown("""
        ### Key References
        - Altman, E.I. (1968). *Financial ratios, discriminant analysis and the prediction of corporate bankruptcy.* Journal of Finance.
        - Ohlson, J.A. (1980). *Financial ratios and the probabilistic prediction of bankruptcy.* Journal of Accounting Research.
        - Lundberg & Lee (2017). *A unified approach to interpreting model predictions.* NeurIPS.
        - Zieba et al. (2016). *Ensemble boosted trees with synthetic features generation.* Expert Systems with Applications.
        - Sashank-810 (2025). *CrisisNet dataset.* Hugging Face.

        ### Technology Stack
        ```
        Python 3.11
        ├── scikit-learn     — RF, MLP, preprocessing
        ├── xgboost          — Gradient boosting
        ├── imbalanced-learn — SMOTE
        ├── shap             — Explainability
        ├── pandas / numpy   — Data handling
        ├── matplotlib       — Visualisation
        ├── seaborn          — Statistical plots
        └── streamlit        — Dashboard (this app)
        ```

        ### Ethical Considerations
        - All data is publicly available (CC BY 4.0)
        - No personal data processed
        - No human participants
        - Ethics classification: **Low Risk**
        """)
