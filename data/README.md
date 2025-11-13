# Data Directory

## Dataset Information

This directory should contain the Bank Customer Churn dataset.

## Download Instructions

1. **Kaggle Dataset**: Download from [Bank Customer Churn Dataset](https://www.kaggle.com/datasets/bank-customer-churn-prediction)
   - Place the CSV file as `churn_data.csv` in this directory

2. **Synthetic Data Generator**: Alternatively, use the synthetic data generator:
   ```bash
   python src/generate_synthetic_data.py
   ```

## File Structure

- `churn_data.csv`: Main dataset file (not tracked in git)
- `README.md`: This file

## Dataset Features

The dataset contains the following features:
- **CreditScore**: Customer credit score
- **Geography**: Customer location (France, Germany, Spain)
- **Gender**: Customer gender
- **Age**: Customer age
- **Tenure**: Number of years with the bank
- **Balance**: Account balance
- **NumOfProducts**: Number of bank products
- **HasCrCard**: Whether customer has credit card (0/1)
- **IsActiveMember**: Whether customer is active (0/1)
- **EstimatedSalary**: Estimated salary
- **Exited**: Churn label (0 = retained, 1 = churned)

## Data Privacy

**Note**: The actual dataset file (`churn_data.csv`) is not tracked in git for privacy and size reasons. Please download it separately or generate synthetic data.

