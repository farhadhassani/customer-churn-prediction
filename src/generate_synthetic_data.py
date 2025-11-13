"""
Generate synthetic customer churn data for testing
"""

import pandas as pd
import numpy as np
from src.config import *


def generate_synthetic_churn_data(n_samples=1000, churn_rate=0.08, random_state=42):
    """
    Generate synthetic customer churn dataset.
    
    Args:
        n_samples: Number of customers
        churn_rate: Expected churn rate (default 8%)
        random_state: Random seed
    
    Returns:
        DataFrame: Synthetic churn dataset
    """
    np.random.seed(random_state)
    
    print(f"Generating synthetic churn data with {n_samples:,} samples...")
    
    # Generate churn labels first (to create correlations)
    churn_labels = np.random.binomial(1, churn_rate, n_samples)
    
    data = {
        'CustomerId': range(1, n_samples + 1),
        'CreditScore': np.random.randint(300, 850, n_samples),
        'Geography': np.random.choice(['France', 'Germany', 'Spain'], n_samples),
        'Gender': np.random.choice(['Male', 'Female'], n_samples),
        'Age': np.random.randint(18, 80, n_samples),
        'Tenure': np.random.randint(0, 10, n_samples),
        'Balance': np.random.lognormal(8.5, 1.5, n_samples),
        'NumOfProducts': np.random.poisson(1.5, n_samples),
        'HasCrCard': np.random.binomial(1, 0.7, n_samples),
        'IsActiveMember': np.random.binomial(1, 0.5, n_samples),
        'EstimatedSalary': np.random.lognormal(10.5, 0.8, n_samples)
    }
    
    # Create correlations with churn
    churn_mask = churn_labels == 1
    
    # Churners tend to be inactive
    data['IsActiveMember'] = np.array(data['IsActiveMember'])
    data['IsActiveMember'][churn_mask] = np.random.binomial(1, 0.2, churn_mask.sum())
    
    # Churners have lower balance
    data['Balance'] = np.array(data['Balance'])
    data['Balance'][churn_mask] = np.random.lognormal(7.5, 1.8, churn_mask.sum())
    
    # Churners have fewer products
    data['NumOfProducts'] = np.array(data['NumOfProducts'])
    data['NumOfProducts'][churn_mask] = np.random.poisson(1.0, churn_mask.sum())
    
    # Churners have shorter tenure
    data['Tenure'] = np.array(data['Tenure'])
    data['Tenure'][churn_mask] = np.random.randint(0, 5, churn_mask.sum())
    
    # Churners have lower credit score
    data['CreditScore'] = np.array(data['CreditScore'])
    data['CreditScore'][churn_mask] = np.random.randint(300, 650, churn_mask.sum())
    
    # Cap values
    data['NumOfProducts'] = np.clip(data['NumOfProducts'], 1, 4)
    data['Balance'] = np.clip(data['Balance'], 0, 250000)
    data['Age'] = np.clip(data['Age'], 18, 80)
    
    # Add churn label
    data['Exited'] = churn_labels
    
    df = pd.DataFrame(data)
    
    print(f"[OK] Generated {len(df):,} customer records")
    print(f"  - Churners: {df['Exited'].sum():,} ({df['Exited'].mean()*100:.2f}%)")
    print(f"  - Retained: {(df['Exited'] == 0).sum():,} ({(df['Exited'] == 0).mean()*100:.2f}%)")
    
    return df


if __name__ == "__main__":
    # Generate and save synthetic data
    df = generate_synthetic_churn_data(n_samples=1000)
    
    # Save to data directory
    import os
    os.makedirs(DATA_DIR, exist_ok=True)
    output_path = os.path.join(DATA_DIR, "churn_data.csv")
    df.to_csv(output_path, index=False)
    print(f"\n[OK] Saved synthetic dataset to {output_path}")
    
    print("\nFirst few rows:")
    print(df.head())

