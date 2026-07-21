# PRODIGY_DS_03

**Prodigy InfoTech Data Science Internship — Task 3**

## Task
Build a decision tree classifier to predict whether a customer will purchase a product or service based on demographic and behavioral data, using the Bank Marketing dataset from the UCI Machine Learning Repository.

## Dataset
`bank-additional-full.csv` — 41,188 customer records from a Portuguese bank's term deposit marketing campaign, sourced from the [Prodigy-InfoTech data-science-datasets repo](https://github.com/Prodigy-InfoTech/data-science-datasets/tree/main/Task%203). Target variable `y`: whether the customer subscribed to a term deposit (`yes`/`no`).

Features include demographic data (age, job, marital status, education), financial info (default/housing/loan status), campaign contact details (contact type, month, day, number of contacts), and social/economic context indicators (employment variation rate, consumer price/confidence index, euribor rate).

## Important note on data leakage
The `duration` column (length of the last call, in seconds) is **excluded from the model**. Per the UCI dataset documentation, this value is only known *after* a call ends, so it can't realistically be used to predict an outcome *before* contacting the customer — including it would inflate performance metrics in a way that wouldn't hold up in a real deployment.

## Approach
1. **Preprocessing** — label-encoded all categorical features (job, marital, education, contact type, month, day of week, previous outcome, etc.); no missing values in the raw data (unknowns are already encoded as their own `"unknown"` category).
2. **Train/test split** — 75/25 stratified split to preserve the class ratio (the target is imbalanced: ~89% "no" vs ~11% "yes").
3. **Model** — `DecisionTreeClassifier` with `class_weight='balanced'` to counter the class imbalance.
4. **Hyperparameter tuning** — `GridSearchCV` (5-fold CV, optimizing F1 score) over `max_depth`, `min_samples_split`, `min_samples_leaf`, and split criterion (gini/entropy).

## Results

| Metric | Score |
|--------|-------|
| Accuracy | 86.6% |
| Precision (Yes) | 43.4% |
| Recall (Yes) | 60.8% |
| F1 Score (Yes) | 0.51 |

Best hyperparameters: `criterion=entropy, max_depth=4, min_samples_leaf=10, min_samples_split=20`

Full classification report and top feature importances are in `model_results.txt`.

## Charts
| # | Chart | Description |
|---|-------|--------------|
| 1 | Confusion matrix | Breakdown of correct/incorrect predictions |
| 2 | ROC curve | Model's discrimination ability across thresholds |
| 3 | Feature importance | Which features drove the tree's decisions most |
| 4 | Decision tree diagram | Visual of the trained tree (top 3 levels) |
| 5 | Class distribution | Shows the ~89/11 imbalance in the target variable |

## Key findings
- The model favors **recall over precision on the minority ("Yes") class** — because of `class_weight='balanced'`, it's tuned to catch more actual subscribers at the cost of more false positives, which is usually the right tradeoff for a marketing use case (missing a genuine prospect is often costlier than one extra unwanted call).
- The **economic/campaign context features** (`nr.employed`, `euribor3m`, number of previous contacts, `poutcome`) were the strongest predictors — customers are more likely to subscribe during favorable economic conditions and if a prior campaign contact succeeded.
- A shallow tree (`max_depth=4`) performed best in cross-validation, suggesting the relationship between features and subscription is fairly simple and a deeper tree would just overfit.

## How to run
```bash
pip install pandas matplotlib seaborn scikit-learn numpy
python decision_tree_bank.py
```
Outputs `model_results.txt` and 5 charts in `charts/`.
