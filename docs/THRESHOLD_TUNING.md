# Cost-Sensitive Threshold Tuning Implementation

## Summary

Added comprehensive cost-sensitive threshold tuning to `src/evaluate.py` to optimize the decision threshold for banking churn prediction, where false negatives (missed churners) are more expensive than false positives (unnecessary interventions).

## Changes Made

### 1. Configuration (`src/config.py`)
- Added `COST_FALSE_NEGATIVE = 5.0` - Cost per missed churner
- Added `COST_FALSE_POSITIVE = 1.0` - Cost per false alarm
- Default 5:1 ratio reflects that missing a churner is 5x more expensive than a false alarm

### 2. New Functions in `src/evaluate.py`

#### `_compute_cost(y_true, y_pred, c_fn, c_fp)`
- Computes expected cost per customer using cost matrix
- Formula: `Cost = C_FN * FN + C_FP * FP`
- Returns cost per customer

#### `_sweep_thresholds(y_true, y_prob, thresholds, c_fn, c_fp)`
- Sweeps probability thresholds from 0.1 to 0.9 (default step: 0.05)
- Computes recall, precision, F1, and cost at each threshold
- Returns DataFrame with all metrics

#### `_find_optimal_thresholds(threshold_df)`
- Finds `best_f1_threshold` - maximizes F1 score
- Finds `best_cost_threshold` - minimizes expected cost
- Returns dictionary with both thresholds and their associated metrics

#### `_plot_threshold_analysis(threshold_df, optimal_thresholds, results_dir)`
- Creates 2x2 subplot showing:
  - Recall vs Threshold
  - Precision vs Threshold
  - F1 Score vs Threshold
  - Cost per Customer vs Threshold
- Marks optimal thresholds with vertical lines
- Saves to `results/threshold_vs_metrics.png`

### 3. Updated `main()` Function
- Performs threshold sweep on primary model predictions
- Finds optimal thresholds
- Generates threshold analysis plot
- Saves threshold analysis CSV (`results/threshold_analysis.csv`)
- Adds optimal thresholds to `results/metrics.json`
- Prints comprehensive evaluation summary with business recommendations

### 4. Enhanced Output
The evaluation now prints:
- Model performance summary (recall, precision, F1, ROC-AUC, PR-AUC)
- Optimal threshold recommendations:
  - T_F1 threshold with recall, precision, F1 metrics
  - T_cost threshold with cost per 1k customers and metrics
- Business recommendation explaining which threshold to use and why

## Output Files

1. **`results/threshold_vs_metrics.png`** - Visualization of metrics vs threshold
2. **`results/threshold_analysis.csv`** - Full threshold sweep data
3. **`results/metrics.json`** - Updated with `optimal_thresholds` section

## Usage

Run evaluation as usual:
```bash
python src/evaluate.py
```

The script will automatically:
1. Load the trained model
2. Evaluate on test set
3. Sweep thresholds and find optimal values
4. Generate plots and save results
5. Print recommendations

## Business Interpretation

The cost-sensitive threshold tuning addresses the banking churn use case where:
- **False Negatives (FN)**: Missing a churner = losing customer CLV ($5K-$50K+)
- **False Positives (FP)**: False alarm = unnecessary intervention ($50-$500)

The `best_cost_threshold` minimizes expected cost, typically resulting in:
- Lower threshold (e.g., 0.25-0.35) to catch more churners
- Higher recall at the cost of more false alarms
- Better business outcomes despite lower precision

## Example Output

```
================================================================================
Optimal Threshold Recommendations
================================================================================

At threshold T_F1 = 0.350:
  Recall = 0.750, Precision = 0.300, F1 = 0.429 for churn=1

At threshold T_cost = 0.250:
  Expected cost per 1k customers = 125.00
  Recall = 0.875, Precision = 0.250, F1 = 0.389 for churn=1

--------------------------------------------------------------------------------
Business Recommendation:
--------------------------------------------------------------------------------
For banking churn prediction, T_cost (0.250) is recommended over T_F1 (0.350) because:
  - Lower threshold prioritizes recall (catching churners)
  - False negatives (missed churners) cost 5x more than false positives
  - Minimizes expected cost: $125.00 per 1,000 customers
  - Catches 87.5% of churners vs 75.0% at T_F1
================================================================================
```

## Next Steps

1. **Update API** (`api/app.py`) to use optimal threshold from `metrics.json` instead of default 0.5
2. **Monitor in production** - Track actual costs vs predicted costs
3. **Tune cost matrix** - Adjust `COST_FALSE_NEGATIVE` and `COST_FALSE_POSITIVE` based on actual business costs
4. **A/B testing** - Compare performance at different thresholds in production

