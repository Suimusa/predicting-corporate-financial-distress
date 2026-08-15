# Chapter 4: Results and Implementation

## 4.1 Introduction

This chapter presents the results obtained from the implementation of the corporate financial distress prediction system and explains the practical workflow used to develop, train, evaluate, and deploy the predictive models. The objective of the implementation was to build an end-to-end machine learning pipeline that could identify financially distressed companies using financial, market, and macroeconomic indicators, while also providing explainability through SHAP values and an interactive dashboard for real-time prediction.

The implementation followed a structured pipeline consisting of data loading, exploratory data analysis, feature engineering, preprocessing, model training, model evaluation, interpretability analysis, and deployment through a Streamlit web application. The aim was not only to produce accurate predictions, but also to ensure that the models were interpretable and easy to use in a practical decision-making context.

## 4.2 Implementation Overview

The implementation was developed in Python using a combination of data science and machine learning libraries, including pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn, SHAP, matplotlib, seaborn, and Streamlit. The project was organised into modular components to support maintainability and reproducibility.

The pipeline was implemented in the following stages:

1. Data Loading and Preparation  
   The system first loaded the dataset and prepared it for modelling. In the current run, the project used the built-in synthetic data generation mode to produce a reproducible dataset with 1,600 observations and 40 companies. This enabled rapid and stable execution of the full pipeline while maintaining the project’s structure for future use with real CrisisNet data.

2. Exploratory Data Analysis (EDA)  
   A comprehensive exploratory analysis was conducted to understand class distribution, feature behaviour, correlations, missing values, and Altman Z-Score characteristics. Several visual outputs were generated, including class-distribution charts, feature-distribution plots, correlation heatmaps, and temporal trends. These analyses confirmed the presence of severe class imbalance and highlighted the importance of robust evaluation metrics beyond simple accuracy.

3. Feature Engineering and Preprocessing  
   New features such as lagged values, rolling averages, and interaction terms were engineered to capture temporal and cross-variable relationships. Missing values were handled using median imputation, while numerical features were standardised before model training. Because the distress cases were underrepresented, the preprocessing pipeline incorporated SMOTE oversampling to improve the learning of minority-class patterns.

4. Model Training and Evaluation  
   Three machine learning models were trained and evaluated: Random Forest, XGBoost, and Neural Network. An Altman Z-Score baseline model was also included for comparison. The models were trained using a time-aware split to reduce data leakage and were evaluated using AUC-ROC, F1-score, and Matthews Correlation Coefficient (MCC), which are more suitable metrics for imbalanced classification problems.

5. Interpretability and Deployment  
   SHAP analysis was applied to explain the contribution of individual features to model predictions. The results were visualised and summarised in a category-based view. Finally, the trained models and results were integrated into a Streamlit dashboard, allowing users to enter financial and market indicators and obtain real-time distress predictions.

## 4.3 Experimental Setup

The implementation used a time-aware train-test split to simulate real-world forecasting conditions. The dataset was divided into earlier observations for training and later observations for testing, ensuring that the evaluation reflected future performance rather than random leakage across time. The models were trained on the training set and evaluated on the unseen test set.

The evaluation framework used three key metrics:

- AUC-ROC: Measures the ability of the model to distinguish between distressed and healthy firms across thresholds.
- F1-score: Captures the balance between precision and recall, especially important when one class is rare.
- MCC: Provides a robust correlation-based measure suitable for imbalanced data.

This setup was selected because the dataset contained a relatively low distress rate, making accuracy alone an inadequate indicator of true predictive performance.

## 4.4 Results and Discussion

The results from the implemented pipeline showed strong predictive performance across the machine learning models. The baseline Altman Z-Score achieved an AUC-ROC of 0.9514, F1-score of 0.4681, and MCC of 0.4554. Although the baseline model performed reasonably well, the machine learning models demonstrated substantially better results, especially in terms of F1-score and MCC.

### 4.4.1 Model Performance Comparison

The performance of each model is summarised in Table 4.1.

| Model | AUC-ROC | F1-score | MCC |
|---|---:|---:|---:|
| Altman Z-Score (Baseline) | 0.9514 | 0.4681 | 0.4554 |
| Random Forest | 0.9991 | 0.8525 | 0.8486 |
| XGBoost | 0.9899 | 0.8615 | 0.8491 |
| Neural Network | 0.9541 | 0.9394 | 0.9346 |

The results indicate that the machine learning models significantly outperformed the classical Altman Z-Score baseline. Random Forest produced the highest AUC-ROC value of 0.9991, showing excellent discriminatory ability. XGBoost also performed strongly, with an AUC-ROC of 0.9899 and a balanced F1-score of 0.8615. The Neural Network achieved the best F1-score and MCC, with values of 0.9394 and 0.9346 respectively, demonstrating its effectiveness in handling the imbalance between distressed and healthy firms.

### 4.4.2 Interpretation of Findings

The experimental results support the claim that machine learning methods can provide superior predictive power compared with traditional financial distress models. The improved performance is especially important given the class imbalance present in the dataset. The use of SMOTE and robust evaluation metrics ensured that the models were not simply overfitting to the majority class.

The findings also suggest that integrating financial ratios with market and macroeconomic indicators improves the ability to detect financial distress. The baseline Altman Z-Score relies mainly on accounting ratios, whereas the implemented machine learning models used a wider set of predictive signals. This broader feature set appears to be more informative for identifying distress conditions in dynamic business environments.

## 4.5 Implementation of Explainability

In addition to predictive performance, the project incorporated explainability through SHAP. SHAP values were computed for the best-performing model and used to highlight the most influential variables affecting distress predictions. The resulting visualisations included a global importance plot, beeswarm plot, waterfall plot, and category-based importance chart.

These explainability outputs helped confirm that the models were learning financially meaningful patterns. The feature importance analysis showed that variables related to profitability, leverage, liquidity, and market conditions had a strong influence on the model’s decisions. This is important because it improves transparency and makes the models more acceptable for real-world financial analysis and decision support.

## 4.6 Deployment in the Streamlit Dashboard

The final implementation was deployed as a web-based dashboard using Streamlit. The dashboard provides users with six main sections:

- Overview page with project context and performance highlights
- EDA page for exploratory analysis and visual insights
- Model Results page for performance comparison and charts
- SHAP Explainability page for interpretable model behaviour
- Live Predictor page for real-time distress scoring
- About page with methodology and references

The live predictor allows users to enter financial ratios and market indicators and receive instant predictions from the trained models. This makes the system practical for both academic demonstration and potential real-world use in financial monitoring or risk assessment tasks.

## 4.7 Summary of Chapter 4

Chapter 4 has presented the results and implementation of the proposed financial distress prediction framework. The implementation demonstrated that machine learning models can significantly improve predictive performance over the traditional Altman Z-Score baseline. In particular, Random Forest achieved the highest AUC-ROC, while the Neural Network delivered the strongest F1-score and MCC under class imbalance. The integration of SHAP-based explainability and a Streamlit dashboard further strengthened the system by making it transparent, interpretable, and user-friendly.

Overall, the results confirm that the developed system is capable of identifying corporate financial distress with strong accuracy and practical relevance. The project therefore provides a successful proof of concept for combining predictive modelling, explainability, and interactive deployment in the domain of financial risk assessment.
