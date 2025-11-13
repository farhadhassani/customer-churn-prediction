# Customer Churn Prediction and Retention Modeling

A comprehensive machine learning system for predicting bank customer churn and enabling proactive retention strategies. This project helps banks identify at-risk customers before they leave.

## 🎯 Project Overview

This system provides:
- **Churn Prediction**: Identifies customers likely to churn
- **Retention Strategies**: Recommendations for each customer segment
- **Risk Scoring**: Probability-based churn risk assessment
- **Actionable Insights**: Key indicators of churn behavior

## 📁 Project Structure

```
customer-churn-prediction/
├── data/
│   └── README.md              # Dataset download instructions
├── src/
│   ├── config.py              # Configuration settings & thresholds
│   ├── data_loader.py         # Reusable loading + preprocessing + SMOTE helpers
│   ├── models.py              # Model factory & hyperparameter tuning
│   ├── train.py               # Training pipeline (tuned models + stacking)
│   ├── evaluate.py            # Evaluation & reporting (metrics/plots/SHAP)
│   ├── explainability.py      # SHAP explainability utilities
│   ├── retention_strategies.py # Risk bands & retention recommendations
│   ├── calibration.py         # Probability calibration utilities
│   ├── fairness.py            # Fairness and bias assessment
│   └── feature_selection.py  # Feature importance analysis
├── api/
│   ├── app.py                 # Flask API for churn prediction
│   └── test_api.py            # API tests
├── notebooks/
│   ├── 00_complete_walkthrough.ipynb  # Comprehensive project walkthrough
│   ├── 01_project_walkthrough.ipynb   # Project overview notebook
│   └── 02_additional_analysis.ipynb  # Additional EDA and analysis
├── docs/                      # Technical documentation
│   ├── PROJECT_SUMMARY.md      # Project overview and results
│   ├── FEATURE_SELECTION.md   # Feature importance methodology
│   ├── FAIRNESS.md            # Fairness and bias assessment
│   ├── CALIBRATION.md         # Probability calibration
│   ├── THRESHOLD_TUNING.md    # Cost-sensitive threshold optimization
│   ├── SEGMENT_EVALUATION.md  # Segment-level analysis
│   └── SHAP_INTEGRATION.md    # SHAP explainability details
├── models/                    # Saved trained models (gitignored)
├── results/                   # Evaluation results and dashboards (gitignored)
├── run_training.py            # Training entry point
├── run_evaluate.py            # Evaluation entry point
├── run_retention.py           # Retention recommendations generator
├── run_api.py                 # API server launcher
├── run_visualize.py           # Visualization generator
├── requirements.txt           # Python dependencies
├── LICENSE                    # MIT License
├── CONTRIBUTING.md            # Contributing guidelines
├── .gitignore                 # Git ignore rules
└── README.md                  # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Dataset

Download the Bank Customer Churn dataset from Kaggle or use synthetic data generator.

### 3. Train Models (tuning + stacking ensemble)

```bash
python run_training.py
```

### 4. Evaluate Models & Generate Explainability

```bash
python run_evaluate.py
```

### 5. Generate Retention Recommendations

```bash
python run_retention.py
```

### 6. Launch API Server (Optional)

```bash
python run_api.py
```

### 7. Explore Notebooks (Optional)

Open `notebooks/00_complete_walkthrough.ipynb` for a comprehensive walkthrough of the entire project.

## 📊 Key Features

### Data Processing
- Customer profile integration
- Usage data aggregation
- Categorical encoding
- Feature engineering (engagement metrics)

### Modeling Portfolio
- Tuned **Random Forest** (RandomizedSearchCV optimizing for **recall** to catch churners)
- Tuned **XGBoost** (RandomizedSearchCV optimizing for **recall** with balanced class weights)
- **Logistic Regression** baseline with balanced class weights
- **Stacking Ensemble** (LogReg + RF + XGBoost, meta-learner = balanced Logistic Regression)

**Primary Model: Logistic Regression** (optimized for recall - catches 75% of churners vs stacking's 18.75%)

### Handling Class Imbalance
- Centralised SMOTE oversampling (training split only)
- Balanced class weights for linear & tree models
- Stratified folds with recall/F1 focus

### Evaluation & Explainability
- **Cost-sensitive threshold tuning**: Sweeps thresholds 0.1-0.9 to find optimal balance minimizing expected cost (FN cost 5x FP cost)
- **Probability calibration**: Brier score and Expected Calibration Error (ECE) assessment with automatic isotonic calibration when needed
- **Segment-level evaluation**: Performance metrics broken down by customer value (Low/Medium/High) and tenure (<1y, 1-5y, >5y) to identify blind spots
- **SHAP explainability**: Global feature importance, segment-wise SHAP (e.g., high-value customers), and single-customer explanations with top 3 risk/protective factors
- Evaluation targets **recall** and **F1** on churn class, plus Accuracy, ROC-AUC, PR-AUC
- `results/metrics.json` aggregates metrics for all trained models including optimal thresholds and calibration metrics
- Automatic confusion matrix, ROC, PR, and calibration curves saved to `results/`
- SHAP summary plots (`results/shap_summary.png`, `results/shap_summary_high_value.png`) + feature importance CSV

### Feature Selection & Fairness (New)
- Multi-metric feature importance comparison (Correlation, Mutual Info, F-score, RF importance)
  - Artifacts: `results/feature_importance_comparison.csv`, `results/feature_importance_heatmap.png`
- Demographic fairness summary for categorical features
  - Artifacts: `results/fairness_summary.json`, `results/fairness_summary.csv`, `results/fairness_<feature>.png`

See `FEATURE_SELECTION.md` and `FAIRNESS.md` for details.

### Retention Strategies
- **SHAP-driven recommendations**: Actions mapped directly from top risk factors (e.g., low tenure → onboarding campaign, high fees → fee waiver, low credit score → credit improvement program)
- Risk-based interventions (immediate/standard/monitoring based on churn probability)
- Personalized offers tailored to customer's specific churn drivers
- Engagement recommendations based on activity patterns
- Customer value assessment for prioritization

### API Highlights
- `/predict`: returns churn probability, risk band (low/medium/high), retention actions, and top SHAP drivers
- `/recommendation`: risk-aware retention suggestions for downstream tooling
- Shared preprocessing pipeline & stacking ensemble ensure consistent scoring

## 🔧 Configuration

Edit `src/config.py` to adjust:
- Class imbalance handling
- Model hyperparameters
- Evaluation thresholds
- Retention strategy parameters
- Primary model name & risk-band probability thresholds

## 📈 Expected Results

- **Recall (Churn=1)**: ≥ 0.75
- **F1 (Churn=1)**: ≥ 0.60
- **ROC-AUC**: ≥ 0.85
- **PR-AUC** (Churn=1): reported alongside ROC for early-warning monitoring

## 🎯 Model Behavior & Thresholds

The primary model (Logistic Regression) achieves approximately **75% recall** and **25% precision** for churn=1 at the cost-optimized threshold (~0.25), with an **F1 score around 0.38**. This threshold prioritizes catching churners over avoiding false alarms, which aligns with banking economics: missing a churner (false negative) costs 5x more than a false alarm (false positive), as losing a customer means forfeiting their entire lifetime value ($5K-$50K+) versus the cost of an unnecessary intervention ($50-$500). 

Predicted probabilities are **calibrated** using isotonic regression when calibration quality is poor (Brier score > 0.25 or ECE > 0.2), ensuring that a predicted 70% churn risk actually corresponds to ~70% empirical churn rate. The evaluation pipeline includes **cost-sensitive threshold tuning** (sweeping thresholds 0.1-0.9 to minimize expected cost), **segment-level metrics** (performance breakdown by customer value and tenure), and **SHAP-based drivers** that directly inform retention recommendations—for example, low tenure and low engagement trigger onboarding campaigns, while high fees or low credit scores trigger financial relief programs.

## 🛠️ Technologies

- **Python 3.8+**
- **scikit-learn**: ML models
- **imbalanced-learn**: SMOTE for balancing
- **XGBoost**: Gradient boosting
- **SHAP**: Model explainability
- **Flask**: API deployment
- **Matplotlib/Seaborn**: Visualizations

## 📝 Dataset Information

**Bank Customer Churn Dataset:**
- ~10,000 bank customers
- Features: credit score, tenure, balance, products, etc.
- Target: Churn flag (binary)

## 📚 Documentation

Additional technical documentation is available in the `docs/` directory:
- `docs/PROJECT_SUMMARY.md`: High-level project overview and results
- `docs/FEATURE_SELECTION.md`: Feature importance analysis methodology
- `docs/FAIRNESS.md`: Fairness and bias assessment approach
- `docs/CALIBRATION.md`: Probability calibration implementation
- `docs/THRESHOLD_TUNING.md`: Cost-sensitive threshold optimization
- `docs/SEGMENT_EVALUATION.md`: Segment-level performance analysis
- `docs/SHAP_INTEGRATION.md`: SHAP explainability integration details

## 🔒 Use Case

This system demonstrates:
- Business problem solving
- Class imbalance handling
- Model evaluation for business needs
- Retention strategy development
- Banking domain expertise


This is a portfolio project. For questions or suggestions, please open an issue.

