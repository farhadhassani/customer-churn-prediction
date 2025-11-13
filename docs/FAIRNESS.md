# Fairness and Demographic Disparity Analysis

We compute churn rates per category for selected categorical features and assess disparity:

- Per-category: total, churned, churn rate
- Per-feature: disparity ratio = max(churn_rate) / min(churn_rate) for categories with at least `min_count` samples
- Representation: flag small categories that may lead to unreliable conclusions

Artifacts:

- `results/fairness_summary.json` – structured per-feature summary including all categories
- `results/fairness_summary.csv` – flat table for downstream analysis
- `results/fairness_<feature>.png` – bar chart of churn rates by category (top categories)

Default analyzed features (only when present in the dataset): `Gender`, `Geography`, `IsActiveMember`, `HasCrCard`.

Use these reports to spot potential blind spots and guide segment-specific improvements or thresholds.


