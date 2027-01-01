# FraudShield AI: Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions on a highly imbalanced dataset, compares models, explains predictions with SHAP, and serves results in a Streamlit dashboard.

Everything is built with free tools only: Google Colab, Python, GitHub and Streamlit Community Cloud.

## Dataset
Kaggle: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Machine Learning Group - ULB).
- 284,807 transactions, 31 columns (`Time`, `V1`-`V28`, `Amount`, `Class`)
- Only 492 frauds (0.17%), so the data is highly imbalanced
- The CSV is not included in this repo because of its size. Download it from Kaggle and place it in Google Drive or a local `data/` folder.

## Project Plan
| Week | Focus | Status |
|------|-------|--------|
| 1 | Exploratory data analysis (EDA) | Done |
| 2 | Train/test split, scaling, Logistic Regression baseline, class weights, SMOTE, Random Forest | Done |
| 3 | XGBoost, model comparison, threshold tuning, SHAP, model saving | Planned |
| 4 | Streamlit dashboard, deployment, final cleanup | Planned |

## Week 1 Findings (EDA)
- No missing values in the dataset.
- Class imbalance: 284,315 normal (99.83%) vs 492 fraud (0.17%). Accuracy alone is misleading here, so precision, recall, F1 and ROC-AUC are used.
- Fraud transactions have a mean amount of 122.21 but a median of only 9.25 (normal: 88.29 and 22.00). Most frauds are small, with a few large ones pulling the mean up.
- V17, V14, V12, V10 and V16 have the strongest (negative) correlation with fraud, but none exceeds 0.33. A single feature is not enough, so a model is needed.

## Week 2 Results (Modelling)
Setup: stratified 80/20 train/test split (test set has 98 frauds), `Time` and `Amount` scaled with RobustScaler fitted on the training set only. SMOTE is applied to the training set only.

| Model | Precision | Recall | F1 | ROC-AUC | Missed frauds | False alarms |
|-------|-----------|--------|-----|---------|---------------|--------------|
| Logistic Regression (baseline) | 0.829 | 0.643 | 0.724 | 0.957 | 35 | 13 |
| Logistic Regression + class weight | 0.061 | 0.918 | 0.114 | 0.972 | 8 | 1,388 |
| Logistic Regression + SMOTE | 0.059 | 0.918 | 0.111 | 0.971 | 8 | 1,439 |
| Random Forest (class weight) | 0.832 | 0.806 | 0.819 | 0.975 | 19 | 16 |

Key takeaways:
- Accuracy is about 99.9% for every model, so it cannot separate good models from bad ones.
- Class weights and SMOTE raised recall but flooded the results with false alarms, a clear precision-recall tradeoff.
- Random Forest gave the best balance (highest F1 and ROC-AUC). Results are based on only 98 test frauds, so small differences should be read with care.

## Repository Structure
- `01_eda.ipynb`: Week 1 EDA notebook
- `02_modeling.ipynb`: Week 2 modelling notebook
- `notes_en.md`: daily project notes

## Tech Stack
Python, pandas, NumPy, matplotlib, seaborn, scikit-learn, imbalanced-learn (more libraries will be added in later weeks).
