# 📉 DistressNet — Corporate Financial Distress Predictor
### MSc Project | 7005SCN Individual Research Project

**Predicting Corporate Financial Distress Using Machine Learning: Evidence from Multi-Source Financial and Market Data**

---

## 📁 Project Structure

```
distress_project/
│
├── data_loader.py          # CrisisNet dataset loading & synthetic data generator
├── eda.py                  # Exploratory Data Analysis (7 chart outputs)
├── preprocessing.py        # Feature engineering, SMOTE, Altman Z-Score baseline
├── models.py               # Random Forest, XGBoost, Neural Network training
├── interpretability.py     # SHAP analysis (global, beeswarm, waterfall, dependence)
├── main.py                 # Master pipeline runner (EDA → models → SHAP → results)
├── app.py                  # Streamlit dashboard (the Artefact)
├── requirements.txt        # Python dependencies
└── outputs/
    ├── eda/                # EDA charts
    ├── models/             # Saved model .pkl files
    ├── shap/               # SHAP plots
    ├── results_summary.csv # Model performance table
    └── pipeline_meta.json  # Metadata for Streamlit app
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Full Pipeline
```bash
# Fast mode (synthetic data, no hyperparameter tuning) — ~2 minutes
python main.py

# Full mode (real CrisisNet data + tuning) — ~30 minutes
python main.py --tune --real-data
```

### 3. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## 📊 What Gets Generated

### EDA Outputs (`outputs/eda/`)
| File | Content |
|---|---|
| `01_class_distribution.png` | Bar + pie chart of class imbalance |
| `02_feature_distributions.png` | Histogram overlays per feature by class |
| `03_correlation_heatmap.png` | Full feature correlation matrix |
| `04_missing_values.png` | Missing value analysis |
| `05_altman_zscore.png` | Z-Score distribution, zones, boxplot |
| `06_temporal_trends.png` | Time series trends by class |
| `07_univariate_importance.png` | Mann-Whitney effect sizes |

### Model Outputs (`outputs/models/`)
- `random_forest.pkl` — Trained RF pipeline
- `xgboost.pkl` — Trained XGBoost pipeline
- `neural_network.pkl` — Trained MLP pipeline

### SHAP Outputs (`outputs/shap/`)
- `shap_global_importance.png` — Bar chart of mean |SHAP|
- `shap_beeswarm.png` — Beeswarm plot (direction + magnitude)
- `shap_waterfall_sample0.png` — Individual company explanation
- `shap_dependence_plots.png` — Top-4 feature dependence
- `shap_category_importance.png` — Aggregated by financial category

### Results
- `outputs/results_summary.csv` — AUC-ROC, F1, MCC for all models
- `outputs/pipeline_meta.json` — Metadata for dashboard

---

## 📉 Streamlit Dashboard Pages

| Page | Content |
|---|---|
| 🏠 Overview | KPI cards, research questions, pipeline diagram |
| 📊 EDA | Interactive class distribution, feature histograms, correlation, Z-Score |
| 🤖 Model Results | Performance table, bar chart, radar chart, lift comparison |
| 🔍 SHAP Explainability | Global importance, category breakdown, interpretation guide |
| 🔮 Live Predictor | Enter financial ratios → get real-time distress probability |
| 📋 About | References, tech stack, ethics statement |

---

## 🧪 Models

| Model | Approach | Imbalance Handling |
|---|---|---|
| Altman Z-Score (1968) | Linear discriminant baseline | None |
| Random Forest | Ensemble (100-200 trees) | SMOTE + class_weight="balanced" |
| XGBoost | Gradient boosting | SMOTE + scale_pos_weight |
| Neural Network (MLP) | 3-layer feedforward | SMOTE |

All ML models use:
- **Time-aware walk-forward train/test split** (no data leakage)
- **5-fold stratified cross-validation** for hyperparameter tuning
- **StandardScaler** normalisation
- **Median imputation** for missing values

---

## 📚 References

- Altman, E.I. (1968). Financial ratios, discriminant analysis and the prediction of corporate bankruptcy. *Journal of Finance.*
- Ohlson, J.A. (1980). Financial ratios and the probabilistic prediction of bankruptcy. *Journal of Accounting Research.*
- Lundberg, S.M. & Lee, S.I. (2017). A unified approach to interpreting model predictions. *NeurIPS.*
- Zieba et al. (2016). Ensemble boosted trees with synthetic features generation. *Expert Systems with Applications.*
- Sashank-810 (2025). CrisisNet dataset. HuggingFace. https://huggingface.co/datasets/Sashank-810/crisisnet-dataset

---

## ⚖️ Ethics
- Dataset: CC BY 4.0 — publicly available secondary data
- No personal data, no human participants
- Ethics classification: **Low Risk**
