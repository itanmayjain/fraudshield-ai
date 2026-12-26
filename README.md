# FraudShield AI: Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions on a highly imbalanced dataset, compares models, explains predictions with SHAP, and serves results in a Streamlit dashboard.

Everything is built with free tools only: Google Colab, Python, GitHub and Streamlit Community Cloud.

## Dataset
Kaggle: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Machine Learning Group - ULB).
- 284,807 transactions, 31 columns (`Time`, `V1`-`V28`, `Amount`, `Class`)
- Only 492 frauds (0.17%), so the data is highly imbalanced
- The CSV is not included in this repo because of its size. Download it from Kaggle and place it in a `data/` folder or in Google Drive.

## Project Plan
| Week | Focus | Status |
|------|-------|--------|
| 1 | Exploratory data analysis (EDA) | Done |
| 2 | Scaling, train/test split, Logistic Regression baseline, metrics, class weights, SMOTE, Random Forest | Planned |
| 3 | XGBoost, model comparison, threshold tuning, SHAP, model saving | Planned |
| 4 | Streamlit dashboard, deployment, final cleanup | Planned |

## Week 1 Findings (EDA)
- No missing values in the dataset.
- Class imbalance: 284,315 normal (99.83%) vs 492 fraud (0.17%). Accuracy alone is misleading here, so precision, recall, F1 and ROC-AUC will be used.
- Fraud transactions have a mean amount of 122.21 but a median of only 9.25 (normal: 88.29 and 22.00). Most frauds are small, with a few large ones pulling the mean up.
- V17, V14, V12, V10 and V16 have the strongest (negative) correlation with fraud, but none exceeds 0.33. A single feature is not enough, so a model is needed.

## Repository Structure
- `01_eda.ipynb`: Week 1 EDA notebook
- `notes_en.md`: daily project notes

## Tech Stack
Python, pandas, NumPy, matplotlib, seaborn (more libraries will be added in later weeks).
