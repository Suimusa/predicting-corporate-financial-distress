"""
main.py
=======
Master pipeline: runs EDA → Preprocessing → Baseline → ML Models → SHAP → saves all results.
Run this file end-to-end before launching the Streamlit app.
"""

import warnings
import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

warnings.filterwarnings("ignore")

from data_loader import load_data
from eda import run_eda
from preprocessing import (
    engineer_features, get_feature_cols, time_aware_split,
    prepare_xy, evaluate_baseline, plot_evaluation_summary
)
from models import train_all_models, evaluate_all
from interpretability import run_interpretability

OUT = Path("outputs")
OUT.mkdir(parents=True, exist_ok=True)


def run_pipeline(tune_hyperparams=False, force_synthetic=True):
    print("\n" + "="*60)
    print("  CORPORATE FINANCIAL DISTRESS PREDICTION PIPELINE")
    print("  MSc Project — Machine Learning & Multi-Source Data")
    print("="*60)

    # ── STEP 1: Load Data ──
    print("\n[STEP 1] Loading dataset...")
    df = load_data(force_synthetic=force_synthetic)
    print(f"  Loaded {len(df):,} observations across {df['company_id'].nunique()} companies")

    # ── STEP 2: EDA ──
    print("\n[STEP 2] Running Exploratory Data Analysis...")
    run_eda(df)

    # ── STEP 3: Feature Engineering ──
    print("\n[STEP 3] Feature engineering...")
    df = engineer_features(df)
    feature_cols = get_feature_cols(df)
    print(f"  Total features after engineering: {len(feature_cols)}")

    # ── STEP 4: Train/Test Split ──
    print("\n[STEP 4] Time-aware train/test split...")
    train, test = time_aware_split(df, test_size=0.2)

    X_train, y_train, X_test, y_test = prepare_xy(train, test, feature_cols)
    print(f"  X_train: {X_train.shape} | y_train distress: {y_train.mean():.2%}")
    print(f"  X_test:  {X_test.shape}  | y_test  distress: {y_test.mean():.2%}")

    # ── STEP 5: Baseline ──
    print("\n[STEP 5] Evaluating Altman Z-Score baseline...")
    baseline_results = evaluate_baseline(test)
    print(f"  Baseline AUC-ROC: {baseline_results['auc_roc']:.4f}")
    print(f"  Baseline F1:      {baseline_results['f1']:.4f}")
    print(f"  Baseline MCC:     {baseline_results['mcc']:.4f}")

    # ── STEP 6: ML Models ──
    print("\n[STEP 6] Training ML models...")
    models = train_all_models(X_train, y_train, tune=tune_hyperparams)

    # ── STEP 7: Evaluate All ──
    print("\n[STEP 7] Evaluating all models...")
    all_results = evaluate_all(models, baseline_results, X_test, y_test)
    plot_evaluation_summary(all_results, feature_names=feature_cols)

    # ── STEP 8: SHAP ──
    print("\n[STEP 8] Running SHAP interpretability analysis...")
    best_model_name = max(
        [(name, res) for name, res in zip(models.keys(),
         [r for r in all_results if r["model"] != "Altman Z-Score (Baseline)"])],
        key=lambda x: x[1]["auc_roc"]
    )[0]
    print(f"  Best model: {best_model_name}")
    shap_vals, feat_imp = run_interpretability(
        models[best_model_name], X_test, feature_cols, model_name=best_model_name
    )

    # ── STEP 9: Save Results ──
    print("\n[STEP 9] Saving results...")
    summary = []
    for res in all_results:
        summary.append({
            "model": res["model"],
            "auc_roc": round(res["auc_roc"], 4),
            "f1": round(res["f1"], 4),
            "mcc": round(res["mcc"], 4),
        })

    results_df = pd.DataFrame(summary)
    results_df.to_csv(OUT / "results_summary.csv", index=False)
    results_df.to_json(OUT / "results_summary.json", orient="records", indent=2)

    # Save feature importance
    feat_imp.to_csv(OUT / "shap_feature_importance.csv")

    # Save metadata for Streamlit app
    meta = {
        "n_companies": int(df["company_id"].nunique()),
        "n_observations": len(df),
        "n_features": len(feature_cols),
        "distress_rate": round(float(df["distress_label"].mean()), 4),
        "train_size": len(train),
        "test_size": len(test),
        "best_model": best_model_name,
        "feature_cols": feature_cols,
    }
    with open(OUT / "pipeline_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n{'='*60}")
    print("✅ PIPELINE COMPLETE")
    print(f"{'='*60}")
    print(f"  Results → {(OUT / 'results_summary.csv').resolve()}")
    print(f"  SHAP    → outputs/shap/")
    print(f"  EDA     → outputs/eda/")
    print(f"  Models  → outputs/models/")
    print(f"\n  Launch Streamlit app:")
    print(f"  $ streamlit run app.py")

    return all_results, models, feature_cols


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true", help="Enable hyperparameter tuning (slower)")
    parser.add_argument("--real-data", action="store_true", help="Download real CrisisNet data from HuggingFace")
    args = parser.parse_args()

    run_pipeline(
        tune_hyperparams=args.tune,
        force_synthetic=not args.real_data
    )
