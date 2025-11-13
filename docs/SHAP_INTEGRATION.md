# SHAP Integration for Retention Strategies

## Summary

Extended SHAP explainability to provide segment-wise analysis and integrate SHAP drivers directly into retention recommendations, making the system more actionable for business users.

## Implementation

### 1. Enhanced `src/explainability.py`

#### New Function: `compute_segment_shap()`
- Computes SHAP values for specific customer segments
- Generates segment-specific summary plots
- Saves to `results/shap_summary_{segment_name}.png`
- Returns DataFrame with feature importance for the segment

**Usage Example:**
```python
high_value_mask = segments.str.contains("High Value", na=False).values
high_value_shap_df = compute_segment_shap(
    model, X_test, feature_names, high_value_mask, "high_value", results_dir
)
```

#### Improved Function: `explain_single_customer()`
- Enhanced documentation
- Returns top 3 positive contributors (risk factors) and top 3 negative contributors (protective factors)
- Clear separation between risk-increasing and risk-decreasing factors

**Returns:**
```python
{
    "positive": {"Tenure": 0.15, "CreditScore": 0.12, "Balance": 0.10},
    "negative": {"IsActiveMember": -0.08, "NumOfProducts": -0.05, "TenureYears": -0.03}
}
```

### 2. Enhanced `src/retention_strategies.py`

#### New Function: `_map_shap_to_actions()`
Maps SHAP drivers to specific retention actions:

- **Tenure-related risks** → `onboarding_campaign`, `loyalty_program_intro`
- **Engagement risks** → `engagement_campaign`, `product_usage_training`
- **Financial risks** → `fee_waiver`, `financial_relief_program`
- **Credit score risks** → `credit_improvement_program`, `tailored_financial_products`
- **Balance risks** → `account_benefits`, `minimum_balance_waiver`
- **Product risks** → `product_bundle_offer`, `cross_sell_campaign`
- **Protective factors** → Reinforce with `loyalty_rewards`, `vip_status`, `product_expansion_offer`

#### Enhanced Function: `generate_retention_recommendations()`
Now accepts SHAP drivers and integrates them into recommendations:

**Parameters:**
- `shap_drivers`: Pre-computed SHAP drivers (optional)
- `model`: Trained model (if SHAP drivers not provided)
- `x_processed`: Processed feature vector (if SHAP drivers not provided)
- `feature_names`: Feature names (if SHAP drivers not provided)

**Returns:**
```python
{
    "risk_level": "high",
    "churn_probability": 0.75,
    "recommended_actions": [
        "discount",
        "upgrade",
        "onboarding_campaign",  # From SHAP: low tenure
        "fee_waiver",  # From SHAP: high fees driving churn
        "credit_improvement_program"  # From SHAP: low credit score
    ],
    "shap_drivers": {
        "top_risk_factors": {"Tenure": 0.15, "CreditScore": 0.12},
        "top_protective_factors": {"IsActiveMember": 0.08}
    }
}
```

### 3. Integration in `src/evaluate.py`

Added segment-wise SHAP analysis for high-value customers:
- Automatically computes SHAP for "High Value" segment after segment evaluation
- Saves plot to `results/shap_summary_high_value.png`
- Prints top drivers in console output

### 4. API Integration (`api/app.py`)

Updated `/predict` and `/recommendation` endpoints to:
- Compute SHAP drivers for each customer
- Pass SHAP drivers to `generate_retention_recommendations()`
- Return SHAP insights in API response

**Example API Response:**
```json
{
  "churn_probability": 0.75,
  "churn_risk_band": "high",
  "top_drivers": {
    "positive": {"Tenure": 0.15, "CreditScore": 0.12},
    "negative": {"IsActiveMember": -0.08}
  },
  "retention_recommendations": {
    "risk_level": "high",
    "recommended_actions": [
      "discount",
      "upgrade",
      "onboarding_campaign",
      "credit_improvement_program"
    ],
    "shap_drivers": {
      "top_risk_factors": {"Tenure": 0.15, "CreditScore": 0.12},
      "top_protective_factors": {"IsActiveMember": 0.08}
    }
  }
}
```

## Business Value

### 1. Actionable Insights
- **Before**: "Customer has 75% churn risk"
- **After**: "Customer has 75% churn risk driven by low tenure and low credit score → Recommend onboarding campaign and credit improvement program"

### 2. Segment-Specific Understanding
- High-value customers may have different churn drivers than low-value customers
- Segment-wise SHAP analysis reveals these differences
- Enables targeted retention strategies per segment

### 3. Personalized Recommendations
- Each customer gets recommendations based on their specific risk factors
- Not just generic "high risk" actions, but actions addressing their specific drivers
- More likely to be effective and cost-efficient

## Example Scenarios

### Scenario 1: Low Tenure + Low Engagement
**SHAP Drivers:**
- Positive: `Tenure` (0.15), `IsActiveMember` (0.12)
- Negative: `NumOfProducts` (-0.05)

**Recommendations:**
- `onboarding_campaign` (address low tenure)
- `engagement_campaign` (address low activity)
- `product_bundle_offer` (leverage product interest)

### Scenario 2: High Fees + Low Credit Score
**SHAP Drivers:**
- Positive: `MonthlyCharges` (0.18), `CreditScore` (0.14)
- Negative: `Balance` (-0.06)

**Recommendations:**
- `fee_waiver` (address high fees)
- `financial_relief_program` (address financial stress)
- `credit_improvement_program` (address credit score)
- `tailored_financial_products` (offer appropriate products)

### Scenario 3: Long Tenure + Multiple Products (Protective)
**SHAP Drivers:**
- Positive: `Balance` (0.08)
- Negative: `Tenure` (-0.12), `NumOfProducts` (-0.10)

**Recommendations:**
- `loyalty_rewards` (reinforce long tenure)
- `vip_status` (recognize loyalty)
- `product_expansion_offer` (leverage product interest)

## Files Modified

1. **`src/explainability.py`**
   - Added `compute_segment_shap()` function
   - Enhanced `explain_single_customer()` documentation

2. **`src/retention_strategies.py`**
   - Added `_map_shap_to_actions()` helper function
   - Enhanced `generate_retention_recommendations()` to accept SHAP drivers

3. **`src/evaluate.py`**
   - Integrated segment-wise SHAP analysis for high-value customers

4. **`api/app.py`**
   - Updated endpoints to compute and use SHAP drivers in recommendations

## Usage

### In Evaluation Pipeline
```bash
python src/evaluate.py
```
Automatically computes segment-wise SHAP for high-value customers.

### In API
```bash
python api/app.py
```

**Request:**
```json
POST /predict
{
  "CreditScore": 600,
  "Tenure": 5,
  "Balance": 5000,
  "NumOfProducts": 1,
  "IsActiveMember": 0
}
```

**Response includes:**
- Churn probability
- Top SHAP drivers (risk and protective factors)
- Personalized retention recommendations based on SHAP drivers

## Next Steps

1. **Expand Segment Analysis**: Add SHAP analysis for other segments (long-tenure, low-value, etc.)
2. **A/B Testing**: Test effectiveness of SHAP-driven recommendations vs generic recommendations
3. **Monitoring**: Track which SHAP-driven actions are most effective
4. **Refinement**: Continuously improve the mapping between SHAP drivers and actions based on results

