"""
Visualizations for Customer Churn Analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

os.chdir(BASE_DIR)

from src.config import *

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


def plot_churn_distribution(df, target_col='Exited', save_path=None):
    """Plot churn vs retained distribution"""
    if target_col not in df.columns:
        print(f"[WARNING] Target column {target_col} not found")
        return
    
    # Convert to binary if needed
    y = df[target_col]
    if y.dtype == 'object':
        y = (y == 'Yes').astype(int)
    else:
        y = y.astype(int)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    churn_counts = y.value_counts()
    axes[0].bar(['Retained', 'Churn'], [churn_counts[0], churn_counts[1]], 
                color=['green', 'red'], alpha=0.7)
    axes[0].set_title('Churn Distribution', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Number of Customers')
    
    for i, count in enumerate([churn_counts[0], churn_counts[1]]):
        axes[0].text(i, count, f'{count:,}', ha='center', va='bottom', fontweight='bold')
    
    axes[1].pie([churn_counts[0], churn_counts[1]], 
                labels=['Retained', 'Churn'],
                colors=['green', 'red'],
                autopct='%1.2f%%',
                startangle=90)
    axes[1].set_title('Churn Rate', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved plot to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_churn_by_feature(df, feature, target_col='Exited', save_path=None):
    """Plot churn rate by feature category"""
    if feature not in df.columns or target_col not in df.columns:
        return
    
    # Convert target to binary
    y = df[target_col]
    if y.dtype == 'object':
        y = (y == 'Yes').astype(int)
    else:
        y = y.astype(int)
    
    # Group by feature
    df_plot = df.copy()
    if df[feature].dtype in ['int64', 'float64']:
        # Create bins for numeric features
        df_plot['feature_bin'] = pd.cut(df[feature], bins=5)
        feature_col = 'feature_bin'
    else:
        feature_col = feature
    
    # Convert target to binary if needed
    y = df_plot[target_col]
    if y.dtype == 'object':
        y = (y == 'Yes').astype(int)
    else:
        y = y.astype(int)
    df_plot['churn_binary'] = y
    
    churn_by_feature = df_plot.groupby(feature_col)['churn_binary'].mean()
    
    plt.figure(figsize=(10, 6))
    churn_by_feature.plot(kind='bar', color='coral', alpha=0.7)
    plt.title(f'Churn Rate by {feature}', fontsize=14, fontweight='bold')
    plt.xlabel(feature)
    plt.ylabel('Churn Rate')
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved plot to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_roc_curves(models_dict, X_test, y_test, save_path=None):
    """Plot ROC curves for all models"""
    plt.figure(figsize=(10, 8))
    
    for model_name, model in models_dict.items():
        if model is None:
            continue
        
        # Get predictions
        if model_name == 'xgboost':
            X_test_np = X_test.values if hasattr(X_test, 'values') else X_test
            y_proba = model.predict_proba(X_test_np)[:, 1]
        else:
            y_proba = model.predict_proba(X_test)[:, 1]
        
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = np.trapz(tpr, fpr)
        
        plt.plot(fpr, tpr, label=f'{model_name.replace("_", " ").title()} (AUC={auc:.3f})', linewidth=2)
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate (Recall)', fontsize=12)
    plt.title('ROC Curves - Churn Prediction Models', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved plot to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_feature_importance_churn(model, feature_names, model_name, save_path=None):
    """Plot feature importance for churn prediction"""
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': 0
    })
    
    if hasattr(model, 'feature_importances_'):
        importance_df['importance'] = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importance_df['importance'] = np.abs(model.coef_[0])
    
    importance_df = importance_df.sort_values('importance', ascending=False).head(15)
    
    plt.figure(figsize=(10, 8))
    sns.barplot(data=importance_df, y='feature', x='importance', palette='Reds_r')
    plt.title(f'Top Features for Churn Prediction - {model_name.replace("_", " ").title()}', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Importance Score')
    plt.ylabel('Feature')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved plot to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_tenure_hist_by_churn(df, tenure_col: str, target_col: str, save_path=None):
    """Histogram of tenure by churn status."""
    if tenure_col not in df.columns or target_col not in df.columns:
        return

    # Prepare target as binary 0/1
    y = df[target_col]
    if y.dtype == 'object':
        y = (y == 'Yes').astype(int)
    else:
        y = y.astype(int)

    no_churn = df[y == 0][tenure_col].dropna()
    churn = df[y == 1][tenure_col].dropna()

    plt.figure(figsize=(12, 6))
    bins = 30
    plt.hist(no_churn, bins=bins, alpha=0.6, label='No Churn', color='green', edgecolor='black')
    plt.hist(churn, bins=bins, alpha=0.6, label='Churn', color='red', edgecolor='black')
    plt.xlabel(tenure_col, fontweight='bold')
    plt.ylabel('Frequency', fontweight='bold')
    plt.title(f'{tenure_col} Distribution by Churn', fontweight='bold')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved plot to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_category_stacked_100(df, feature: str, target_col: str, save_path=None):
    """100% stacked bar: churn vs no churn by categorical feature."""
    if feature not in df.columns or target_col not in df.columns:
        return

    # Prepare target as labels
    y = df[target_col]
    if y.dtype != 'object':
        y_lab = y.map({0: 'No', 1: 'Yes'})
    else:
        y_lab = y

    grouped = df.groupby([feature, y_lab]).size().reset_index(name='count')
    totals = grouped.groupby(feature)['count'].transform('sum')
    grouped['rate'] = (grouped['count'] / totals) * 100

    pivot = grouped.pivot(index=feature, columns=target_col, values='rate').fillna(0)
    pivot = pivot[['No', 'Yes']] if set(['No', 'Yes']).issubset(pivot.columns) else pivot

    pivot.plot(kind='barh', stacked=True, color={'Yes': '#E74C3C', 'No': '#2ECC71'})
    plt.xlabel('Percentage (%)')
    plt.ylabel(feature)
    plt.title(f'100% Stacked Bar - {feature} by Churn', fontweight='bold')
    plt.legend(title='Churn Label', loc='lower right')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved plot to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_churn_rate_by_category(df, feature: str, target_col: str, save_path=None, min_count: int = 20):
    """Bar chart of churn rate by category for a categorical feature (filters rare categories)."""
    if feature not in df.columns or target_col not in df.columns:
        return

    y = df[target_col]
    if y.dtype == 'object':
        y = (y == 'Yes').astype(int)
    else:
        y = y.astype(int)

    tmp = df.copy()
    tmp['__y__'] = y
    agg = tmp.groupby(feature)['__y__'].agg(['count', 'sum'])
    agg['churn_rate_pct'] = agg['sum'] / agg['count'] * 100
    agg = agg[agg['count'] >= min_count].sort_values('churn_rate_pct', ascending=False)

    plt.figure(figsize=(12, max(4, 0.4 * len(agg))))
    plt.barh(agg.index.astype(str), agg['churn_rate_pct'], color='coral', edgecolor='black', alpha=0.8)
    plt.xlabel('Churn Rate (%)', fontsize=12, fontweight='bold')
    plt.ylabel(feature, fontsize=12, fontweight='bold')
    plt.title(f'Churn Rate by {feature}', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    for i, (cat, row) in enumerate(agg.iterrows()):
        plt.text(row['churn_rate_pct'] + 0.5, i, f"{row['churn_rate_pct']:.1f}% (n={int(row['count'])})", va='center')
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved plot to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_churn_reason_distribution(df, reason_col: str, save_path=None):
    """Horizontal bar chart of churn reasons, if available."""
    if reason_col not in df.columns:
        return

    counts = df[reason_col].value_counts(ascending=False)
    keys = counts.index.astype(str)
    values = counts.values

    plt.figure(figsize=(12, max(6, 0.4 * len(keys))))
    plt.barh(keys, values, color='coral', edgecolor='black', alpha=0.7)
    for i, v in enumerate(values):
        plt.text(v + 0.5, i, str(v), va='center', fontweight='bold')
    plt.xlabel('Number of Customers', fontsize=12, fontweight='bold')
    plt.ylabel('Churn Reason', fontsize=12, fontweight='bold')
    plt.title('Reasons for Customer Churn', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved plot to {save_path}")
    else:
        plt.show()
    plt.close()


def main():
    """Main visualization pipeline"""
    print("="*60)
    print("Customer Churn Prediction - Visualization")
    print("="*60)
    
    # Load data
    try:
        from src.data_loader import load_data
        df, target_col = load_data()
    except FileNotFoundError:
        from src.generate_synthetic_data import generate_synthetic_churn_data
        df = generate_synthetic_churn_data(1000)
        target_col = 'Exited'
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    print("\nGenerating visualizations...")
    
    # Churn distribution
    plot_churn_distribution(df, target_col, 
                           os.path.join(RESULTS_DIR, "churn_distribution.png"))
    
    # Churn by key features
    if 'IsActiveMember' in df.columns:
        plot_churn_by_feature(df, 'IsActiveMember', target_col,
                             os.path.join(RESULTS_DIR, "churn_by_active_member.png"))
    
    if 'NumOfProducts' in df.columns:
        plot_churn_by_feature(df, 'NumOfProducts', target_col,
                             os.path.join(RESULTS_DIR, "churn_by_products.png"))
    
    # Load models and plot ROC curves
    from src.models import ChurnPredictionModels
    from src.data_loader import preprocess_data
    
    try:
        X_train, X_test, y_train, y_test, scaler, encoders = preprocess_data(
            df, target_col=target_col, use_smote=USE_SMOTE
        )
        
        models = ChurnPredictionModels()
        models.load_all_models()
        
        models_dict = {name: models.get_model(name) for name in models.model_names}
        plot_roc_curves(models_dict, X_test, y_test,
                       os.path.join(RESULTS_DIR, "roc_curves.png"))
        
        # Feature importance
        feature_names = X_test.columns.tolist()
        for model_name in models.model_names:
            model = models.get_model(model_name)
            if model:
                plot_feature_importance_churn(
                    model, feature_names, model_name,
                    os.path.join(RESULTS_DIR, f"{model_name}_feature_importance.png")
                )
    except Exception as e:
        print(f"[WARNING] Could not create model visualizations: {e}")
    
    print("\n" + "="*60)
    print("[OK] Visualization complete!")
    print(f"All plots saved to {RESULTS_DIR}")
    print("="*60)


if __name__ == "__main__":
    main()

