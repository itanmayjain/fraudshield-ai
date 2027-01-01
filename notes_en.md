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
1. What I did: Added English headings to the notebook, ran all cells so outputs are saved, and uploaded the notebook, notes and README to
   GitHub.     
2. Why: So the project is easy to read for recruiters and my progress is saved online.
3. Result: 01_eda.ipynb, README.md, notes_en.md and .gitignore are in the fraudshield-ai repo. The dataset was not uploaded because of its
   size.s

## Day 6 - Train/test split and scaling
1. What I did: Separated features (X) and target (y), split the data 80/20 with stratify, and scaled Time and Amount with RobustScaler 
   fitted on the training set only.
2. Why: To evaluate the model on data it has never seen, keep the fraud ratio equal in both sets, and put Time and Amount on a similar 
   scale.
3. Result: Train has 227,845 rows (394 frauds) and test has 56,962 rows (98 frauds), both about 0.17% fraud. After scaling, the median of 
   Time and Amount is 0, and large Amount outliers remain. 

## Day 7 - Logistic Regression baseline
1. What I did: Trained a Logistic Regression model and evaluated it on the test set with accuracy, confusion matrix, precision, recall, F1     
   and ROC-AUC.
2. Why: To get a simple baseline that later models can be compared against, using metrics that work on imbalanced data.
3. Result: Accuracy is 0.9992, but fraud recall is only 0.643 (63 of 98 caught, 35 missed) with precision 0.829, F1 0.724 and ROC-AUC 
   0.957. Accuracy looks great but hides the missed frauds, so recall and F1 matter more.  

## Day 8 - Class weights
1. What I did: Retrained Logistic Regression with class_weight='balanced' and compared it with the baseline on the test set.
2. Why: To make the model pay more attention to the rare fraud class and raise recall.
3. Result: Recall rose from 0.643 to 0.918 (8 frauds missed instead of 35) and ROC-AUC from 0.957 to 0.972, but precision fell from 0.829 
   to 0.061 (1,388 false alarms instead of 13). This shows the precision-recall tradeoff.

## Day 9 - SMOTE
1. What I did: Applied SMOTE to the training set only (balancing it to 227,451 samples per class) and retrained Logistic Regression, then 
   evaluated on the untouched test set.
2. Why: To give the model more fraud examples and compare SMOTE with class weights as an imbalance-handling method.
3. Result: SMOTE gave recall 0.918 (8 frauds missed) and ROC-AUC 0.971, but precision was only 0.059 (1,439 false alarms), almost 
   identical to class weights. Both methods trade precision for recall with Logistic Regression.

## Day 10 - Random Forest
1. What I did: Trained a Random Forest (100 trees, max_depth 12, class_weight='balanced') and evaluated it on the untouched test set.
2. Why: To try a more flexible model than Logistic Regression and see whether it balances precision and recall better.
3. Result: Random Forest gave precision 0.832, recall 0.806, F1 0.819 and ROC-AUC 0.975 with only 16 false alarms and 19 missed frauds. It 
   has the best F1 so far, against Logistic Regression where class weights and SMOTE raised recall to 0.918 but dropped precision to about   
   0.06.

## Day 11 - Week 2 cleanup and GitHub upload
1. What I did: Built a comparison table for all four models, added English headings to the modelling notebook, and uploaded the notebook, 
   updated README and notes to GitHub.
2. Why: To present Week 2 clearly for recruiters and keep my progress saved online.
3. Result: The repo now has 01_eda.ipynb and 02_modeling.ipynb, and the comparison table shows Random Forest with the best balance 
   (precision 0.832, recall 0.806, F1 0.819, ROC-AUC 0.975).
