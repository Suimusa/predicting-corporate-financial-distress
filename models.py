"""
models.py
=========
Random Forest, XGBoost, and Neural Network training with hyperparameter tuning.
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from preprocessing import build_smote_pipeline, evaluate_model

warnings.filterwarnings("ignore")

MODELS_DIR = Path("outputs/models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


# ─────────────────────────────────────────────
# 1. RANDOM FOREST
# ─────────────────────────────────────────────
def train_random_forest(X_train, y_train, tune=True):
    print("\n[1/3] Training Random Forest...")
    rf = RandomForestClassifier(random_state=42, n_jobs=-1, class_weight="balanced")

    if tune:
        param_grid = {
            "clf__n_estimators": [100, 200],
            "clf__max_depth": [None, 10, 20],
            "clf__min_samples_split": [2, 5],
            "clf__max_features": ["sqrt", "log2"],
        }
        pipeline = build_smote_pipeline(rf)
        search = GridSearchCV(pipeline, param_grid, cv=CV, scoring="roc_auc",
                              n_jobs=-1, verbose=0, refit=True)
        search.fit(X_train, y_train)
        best = search.best_estimator_
        print(f"  Best params: {search.best_params_}")
        print(f"  CV AUC-ROC:  {search.best_score_:.4f}")
    else:
        best = build_smote_pipeline(rf)
        best.set_params(clf__n_estimators=200, clf__max_depth=10)
        best.fit(X_train, y_train)

    joblib.dump(best, MODELS_DIR / "random_forest.pkl")
    print("  ✓ Saved: random_forest.pkl")
    return best


# ─────────────────────────────────────────────
# 2. XGBOOST
# ─────────────────────────────────────────────
def train_xgboost(X_train, y_train, tune=True):
    print("\n[2/3] Training XGBoost...")
    scale_pos = int((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    xgb = XGBClassifier(
        random_state=42, n_jobs=-1, eval_metric="auc",
        scale_pos_weight=scale_pos, use_label_encoder=False,
        verbosity=0
    )

    if tune:
        param_grid = {
            "clf__n_estimators": [100, 200],
            "clf__max_depth": [3, 6],
            "clf__learning_rate": [0.05, 0.1],
            "clf__subsample": [0.8, 1.0],
            "clf__colsample_bytree": [0.8, 1.0],
        }
        pipeline = build_smote_pipeline(xgb)
        search = GridSearchCV(pipeline, param_grid, cv=CV, scoring="roc_auc",
                              n_jobs=-1, verbose=0, refit=True)
        search.fit(X_train, y_train)
        best = search.best_estimator_
        print(f"  Best params: {search.best_params_}")
        print(f"  CV AUC-ROC:  {search.best_score_:.4f}")
    else:
        best = build_smote_pipeline(xgb)
        best.set_params(clf__n_estimators=200, clf__max_depth=6, clf__learning_rate=0.1)
        best.fit(X_train, y_train)

    joblib.dump(best, MODELS_DIR / "xgboost.pkl")
    print("  ✓ Saved: xgboost.pkl")
    return best


# ─────────────────────────────────────────────
# 3. NEURAL NETWORK
# ─────────────────────────────────────────────
def train_neural_network(X_train, y_train, tune=True):
    print("\n[3/3] Training Neural Network (MLP)...")
    mlp = MLPClassifier(random_state=42, max_iter=500, early_stopping=True,
                        validation_fraction=0.1, n_iter_no_change=15)

    if tune:
        param_grid = {
            "clf__hidden_layer_sizes": [(64, 32), (128, 64, 32), (64, 64)],
            "clf__activation": ["relu", "tanh"],
            "clf__alpha": [0.0001, 0.001],
            "clf__learning_rate_init": [0.001, 0.01],
        }
        pipeline = build_smote_pipeline(mlp)
        search = GridSearchCV(pipeline, param_grid, cv=CV, scoring="roc_auc",
                              n_jobs=-1, verbose=0, refit=True)
        search.fit(X_train, y_train)
        best = search.best_estimator_
        print(f"  Best params: {search.best_params_}")
        print(f"  CV AUC-ROC:  {search.best_score_:.4f}")
    else:
        best = build_smote_pipeline(mlp)
        best.set_params(clf__hidden_layer_sizes=(128, 64, 32), clf__alpha=0.001)
        best.fit(X_train, y_train)

    joblib.dump(best, MODELS_DIR / "neural_network.pkl")
    print("  ✓ Saved: neural_network.pkl")
    return best


# ─────────────────────────────────────────────
# 4. TRAIN ALL MODELS
# ─────────────────────────────────────────────
def train_all_models(X_train, y_train, tune=True):
    """Train RF, XGBoost, and Neural Network. Returns dict of fitted pipelines."""
    print(f"\n{'='*50}")
    print("MODEL TRAINING")
    print(f"Train size: {X_train.shape}, Distress rate: {y_train.mean():.2%}")
    print(f"Hyperparameter tuning: {'ON' if tune else 'OFF (fast mode)'}")
    print(f"{'='*50}")

    models = {}
    models["Random Forest"] = train_random_forest(X_train, y_train, tune=tune)
    models["XGBoost"] = train_xgboost(X_train, y_train, tune=tune)
    models["Neural Network"] = train_neural_network(X_train, y_train, tune=tune)

    print(f"\n✅ All models trained and saved to: {MODELS_DIR.resolve()}")
    return models


# ─────────────────────────────────────────────
# 5. EVALUATE ALL MODELS
# ─────────────────────────────────────────────
def evaluate_all(models, baseline_results, X_test, y_test):
    """Evaluate all ML models + baseline and return results list."""
    all_results = [baseline_results]
    for name, model in models.items():
        res = evaluate_model(model, X_test, y_test, model_name=name)
        all_results.append(res)

    # Summary table
    print(f"\n{'='*60}")
    print("FINAL RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"{'Model':<30} {'AUC-ROC':>8} {'F1':>8} {'MCC':>8}")
    print(f"{'─'*60}")
    for res in all_results:
        print(f"{res['model']:<30} {res['auc_roc']:>8.4f} {res['f1']:>8.4f} {res['mcc']:>8.4f}")
    print(f"{'='*60}")

    return all_results


# ─────────────────────────────────────────────
# 6. LOAD SAVED MODELS
# ─────────────────────────────────────────────
def load_models():
    """Load all saved model pipelines from disk."""
    models = {}
    for name, fname in [
        ("Random Forest", "random_forest.pkl"),
        ("XGBoost", "xgboost.pkl"),
        ("Neural Network", "neural_network.pkl"),
    ]:
        path = MODELS_DIR / fname
        if path.exists():
            models[name] = joblib.load(path)
            print(f"  Loaded: {fname}")
        else:
            print(f"  Not found: {fname} — run training first")
    return models


if __name__ == "__main__":
    from data_loader import load_data
    from preprocessing import engineer_features, get_feature_cols, time_aware_split, prepare_xy, evaluate_baseline

    df = load_data(force_synthetic=True)
    df = engineer_features(df)
    feature_cols = get_feature_cols(df)
    train, test = time_aware_split(df)
    X_train, y_train, X_test, y_test = prepare_xy(train, test, feature_cols)

    baseline = evaluate_baseline(test)
    models = train_all_models(X_train, y_train, tune=False)  # fast mode
    all_results = evaluate_all(models, baseline, X_test, y_test)
