# Performance Metrics Analysis & Business Interpretation

## Current Model Performance Summary

### Primary Model (Stacking Ensemble)
- **Recall (Churn=1)**: 0.1875 (18.75%) ⚠️ **CRITICALLY LOW**
- **Precision (Churn=1)**: 0.375 (37.5%)
- **F1 (Churn=1)**: 0.25
- **ROC-AUC**: 0.772
- **PR-AUC**: 0.269

### Best Single Model (Logistic Regression)
- **Recall (Churn=1)**: 0.75 (75%) ✅ **ACCEPTABLE**
- **Precision (Churn=1)**: 0.25 (25%)
- **F1 (Churn=1)**: 0.375
- **ROC-AUC**: 0.816
- **PR-AUC**: 0.428

### Test Set Characteristics
- **Total samples**: 200
- **Churners**: 16 (8% churn rate)
- **Retained**: 184 (92%)

### Confusion Matrix Breakdown (Stacking Model)
- **True Positives (TP)**: 3 (correctly identified churners)
- **False Negatives (FN)**: 13 (missed churners) ⚠️ **CRITICAL**
- **False Positives (FP)**: 5 (false alarms)
- **True Negatives (TN)**: 179 (correctly identified retained customers)

---

## Business Interpretation

### Model Behavior Classification

**Stacking Ensemble: HIGH PRECISION / LOW RECALL**
- The stacking model is **extremely conservative** - it only flags 3 out of 16 actual churners
- When it does flag someone, it's right 37.5% of the time
- **This is TERRIBLE for churn prediction** where false negatives are expensive

**Logistic Regression: HIGH RECALL / LOW PRECISION**
- Catches 12 out of 16 churners (75% recall)
- Has more false alarms (false positives), but this is acceptable trade-off
- **This is MUCH BETTER for churn use case**

### Cost-Benefit Analysis

In banking churn scenarios:
- **False Negative Cost**: Missing a churner means losing a customer entirely. Average customer lifetime value (CLV) can be $5,000-$50,000+ depending on segment.
- **False Positive Cost**: Offering retention incentives to a customer who wouldn't have churned costs $50-$500 per intervention.

**Current Stacking Model Impact:**
- Misses **13 churners** → Potential revenue loss: $65,000 - $650,000+ (conservative estimate)
- Flags 5 false alarms → Wasted intervention cost: $250 - $2,500
- **Net impact: Catastrophic for business**

**Logistic Regression Impact:**
- Misses **4 churners** → Potential revenue loss: $20,000 - $200,000+
- Flags more false alarms, but catches 3x more churners
- **Net impact: Much better, but still room for improvement**

### ROC-AUC vs PR-AUC Analysis

**Stacking Model:**
- ROC-AUC: 0.772 (moderate)
- PR-AUC: 0.269 (poor)
- **Gap indicates severe class imbalance impact** - ROC-AUC is inflated by the majority class

**Logistic Regression:**
- ROC-AUC: 0.816 (good)
- PR-AUC: 0.428 (moderate)
- **More consistent metrics** - better handling of minority class

**Interpretation:**
- The large gap between ROC-AUC and PR-AUC for stacking (0.772 vs 0.269) suggests the model is performing poorly on the minority class despite decent overall separation
- PR-AUC is the more informative metric for imbalanced churn prediction
- Logistic regression's PR-AUC (0.428) is 59% higher than stacking (0.269), confirming it's better suited for this problem

---

## Root Cause Analysis

### Why Stacking Underperforms

1. **Meta-learner Optimization**: The stacking meta-learner (Logistic Regression) is optimizing for overall accuracy, not recall for churn class
2. **Base Model Aggregation**: The ensemble averages predictions, which tends toward conservative behavior
3. **Threshold Selection**: Default 0.5 threshold is inappropriate for imbalanced churn prediction
4. **Metric Optimization**: Training uses ROC-AUC, but we need recall-focused optimization

### Why Logistic Regression Performs Better

1. **Class Weights**: Balanced class weights explicitly prioritize minority class
2. **Linear Decision Boundary**: More interpretable and less prone to overfitting to majority class
3. **Direct Optimization**: Can be tuned directly for recall via threshold adjustment

---

## Recommendations

### Immediate Actions

1. **Change Primary Model**: Switch from stacking to logistic regression OR retrain stacking with recall-focused optimization
2. **Threshold Tuning**: Lower decision threshold from 0.5 to ~0.25-0.35 to increase recall
3. **Metric Optimization**: Change training objective from ROC-AUC to F1 or recall for churn class
4. **Meta-learner Adjustment**: If keeping stacking, use class_weight='balanced' and optimize for recall

### Long-term Improvements

1. **Cost-Sensitive Learning**: Incorporate explicit cost matrix (FN cost >> FP cost)
2. **Threshold Optimization**: Use PR curve to find optimal threshold balancing recall/precision
3. **Ensemble Strategy**: Consider soft voting with recall-weighted base models instead of stacking
4. **Feature Engineering**: Focus on features with highest SHAP importance (Tenure, CreditScore, IsActiveMember)

---

## Conclusion

**The current stacking ensemble is FAILING the business objective.** With only 18.75% recall, it's missing 81% of churners, which translates to massive revenue loss. 

**Logistic regression should be the primary model** until stacking can be retrained with recall-focused optimization. The 75% recall, while not perfect, is 4x better than stacking and aligns with business priorities where catching churners is more important than avoiding false alarms.

**Next Steps:**
1. Update `config.py` to set `PRIMARY_MODEL_NAME = "logistic_regression"`
2. Retrain stacking with recall-focused scoring
3. Implement threshold optimization based on PR curve
4. Add cost-sensitive evaluation metrics

