# Feature Selection and Importance Comparison

This project now computes multiple feature relevance measures on the training set (preprocessed numeric features), inspired by robust approaches from the Telco churn analysis notebook:

- Correlation (absolute point-biserial) with the binary target
- Mutual Information (mutual_info_classif)
- ANOVA F-score (f_classif)
- Random Forest feature importance

All four measures are normalized to [0,1] and aggregated into an `Average_Score` to provide a stable ranking. Two artifacts are produced per evaluation:

- `results/feature_importance_comparison.csv` – full table of features and scores
- `results/feature_importance_heatmap.png` – heatmap for top features across methods

This helps identify consistent drivers across methods and avoid over-reliance on a single metric.


