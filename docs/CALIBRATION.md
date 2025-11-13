# Probability Calibration Implementation

## Summary

Added comprehensive probability calibration checks to ensure predicted probabilities are trustworthy for churn risk scoring. This is critical because absolute probabilities matter for risk assessment, not just ranking.

## Implementation

### New Module: `src/calibration.py`

#### Functions:

1. **`compute_brier_score(y_true, y_prob)`**
   - Computes Brier score (mean squared error of probabilities)
   - Lower is better (perfect = 0.0)
   - Random baseline ≈ 0.25 for balanced classes

2. **`plot_calibration_curve(y_true, y_prob, model_name, output_path, n_bins=10)`**
   - Creates reliability curve (calibration plot)
   - Bins predicted probabilities and plots predicted vs actual frequency
   - Computes Brier score and Expected Calibration Error (ECE)
   - Saves plot to `results/calibration_curve.png`

3. **`assess_calibration_quality(y_true, y_prob)`**
   - Assesses calibration quality based on Brier score and ECE
   - Returns quality label ("well", "moderately", "poorly") and interpretation
   - Thresholds:
     - Excellent: Brier < 0.1, ECE < 0.05
     - Good: Brier < 0.15, ECE < 0.1
     - Acceptable: Brier < 0.25, ECE < 0.2
     - Poor: Otherwise

4. **`calibrate_model(model, X_train, y_train, method='isotonic')`**
   - Wraps model with `CalibratedClassifierCV`
   - Methods: 'isotonic' (non-parametric) or 'sigmoid' (Platt scaling)
   - Uses cross-validation to prevent overfitting

5. **`print_calibration_summary(y_true, y_prob, model_name, sample_bins=[0.3, 0.5, 0.7])`**
   - Prints human-readable calibration summary
   - Shows empirical churn rates at sample probability bins
   - Example: "Predicted ~0.5: 45.2% actually churned (n=23 samples)"

### Integration in `src/evaluate.py`

1. **Calibration Assessment**
   - After threshold analysis, assesses calibration of primary model
   - Generates calibration curve plot
   - Prints calibration summary with empirical rates

2. **Automatic Calibration (if poor)**
   - If calibration is "poor", automatically applies `CalibratedClassifierCV`
   - Uses isotonic regression (better for non-sigmoid distributions)
   - Compares metrics before/after calibration:
     - Brier score and ECE
     - Recall, Precision, F1, PR-AUC at optimal threshold

3. **Output Files**
   - `results/calibration_curve.png` - Original model calibration
   - `results/calibration_curve_calibrated.png` - Calibrated model (if applied)
   - `results/metrics.json` - Updated with calibration metrics

## Example Output

```
================================================================================
Probability Calibration Assessment
================================================================================
Brier Score: 0.1234 (lower is better, perfect=0.0)
Calibration Quality: GOOD (well calibrated)

Empirical Churn Rates at Predicted Probabilities:
  Predicted ~0.3: 28.5% actually churned (n=45 samples)
  Predicted ~0.5: 48.2% actually churned (n=23 samples)
  Predicted ~0.7: 72.1% actually churned (n=12 samples)

📊 Calibration Summary: Probabilities are well calibrated. Predicted ~0.5 risk 
actually churns ~48.2% of the time (n=23 samples).
```

If calibration is poor:
```
⚠️  Calibration is poor. Attempting to improve with CalibratedClassifierCV...

--------------------------------------------------------------------------------
Calibration Improvement Comparison
--------------------------------------------------------------------------------
Brier Score: 0.2345 → 0.1234
ECE: 0.1567 → 0.0456

At threshold 0.250:
  Recall: 0.750 → 0.812
  Precision: 0.250 → 0.275
  F1: 0.375 → 0.410
  PR-AUC: 0.428 → 0.456
```

## Metrics Saved

The `results/metrics.json` file now includes:
```json
{
  "calibration": {
    "brier_score": 0.1234,
    "ece": 0.0456,
    "calibration_quality": "good",
    "calibration_applied": false,
    "calibrated_metrics": {
      "brier_score": 0.1234,
      "ece": 0.0456,
      "recall_churn": 0.812,
      "precision_churn": 0.275,
      "f1_churn": 0.410,
      "pr_auc": 0.456
    }
  }
}
```

## Why Calibration Matters

For churn risk scoring:
- **Ranking is not enough**: We need trustworthy absolute probabilities
- **Business decisions**: "70% churn risk" should mean ~70% actually churn
- **Risk bands**: Calibrated probabilities enable accurate risk segmentation
- **Cost-benefit analysis**: Trustworthy probabilities improve threshold selection

## Usage

Run evaluation as usual:
```bash
python src/evaluate.py
```

The script automatically:
1. Assesses calibration of primary model
2. Generates calibration curve plot
3. Applies calibration if quality is poor
4. Compares metrics before/after calibration
5. Saves all results to `results/`

## Next Steps

1. **Monitor calibration in production** - Track calibration drift over time
2. **Update API** - Use calibrated model if calibration was applied
3. **A/B testing** - Compare calibrated vs uncalibrated models in production
4. **Tune calibration method** - Experiment with isotonic vs sigmoid scaling

