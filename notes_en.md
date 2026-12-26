# FraudShield AI: Daily Notes (Week 1)

## Day 1 - Data loading
1. What I did: Set up Google Colab, loaded creditcard.csv from Drive, and inspected it with shape, head, info and isnull.
2. Why: To understand the size, columns and missing values before modelling.
3. Result: 284,807 transactions and 31 columns (Time, V1-V28, Amount, Class), with 0 missing values.

## Day 2 - Class imbalance
1. What I did: Counted fraud vs normal transactions with value_counts() and plotted a bar chart.
2. Why: To check whether the data is balanced, since that decides the metrics and models.
3. Result: Normal 284,315 (99.83%) and fraud 492 (0.17%). The data is highly imbalanced, so accuracy alone is not enough.

## Day 3 - Amount and Time
1. What I did: Plotted Amount and Time histograms and compared Amount for fraud vs normal using groupby.
2. Why: To see whether fraud differs from normal in amount or time.
3. Result: Fraud mean Amount is 122.21 but median is only 9.25 (normal: 88.29 and 22.00). Most frauds are small, with a few large ones pulling the mean up.

## Day 4 - Correlation
1. What I did: Computed df.corr(), drew a heatmap and a boxplot, and found the columns most related to fraud.
2. Why: To find which features are most useful for catching fraud.
3. Result: V17 (-0.33), V14 (-0.30), V12 (-0.26), V10 (-0.22) and V16 (-0.20) are most related to fraud. All are negative, and none exceeds 0.33, so a single feature is not enough and a model is needed.

## Day 5 - Notebook cleanup and GitHub upload
1. What I did: Added English headings to the notebook, ran all cells so outputs are saved, and uploaded the notebook, notes and README to GitHub.
2. Why: So the project is easy to read for recruiters and my progress is saved online.
3. Result: 01_eda.ipynb, README.md, notes_en.md and .gitignore are in the fraudshield-ai repo. The dataset was not uploaded because of its size.
