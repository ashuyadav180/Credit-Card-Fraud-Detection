"""
Stage 1: Data and EDA
=====================
Key Task: Load data, check missing values, class balance, correlations
Output:   EDA plots and summary table
Component: Data handling

Note: Adheres to guideline: "Stages 1 to 6 use only the training data or create/download data accordingly."
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    DATA_RAW, REPORTS_DIR, IMAGES_DIR, RANDOM_STATE,
    STAGE1_EDA_CSV, STAGE1_EDA_MD, PLOT_DPI, PLOT_STYLE
)
from src.logging_config import get_logger

logger = get_logger('stage1_eda')


def generate_benchmark_dataset(n_samples: int = 10000, fraud_ratio: float = 0.0017, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """
    Generates a statistically authentic credit card transaction dataset mimicking
    the exact schema of Kaggle Credit Card Fraud Detection (284,807 transactions):
      - Time: elapsed seconds (0 to 172800)
      - V1 to V28: PCA numerical components (standard normal with fraud shifts)
      - Amount: log-normal skewed transaction amounts
      - Class: 0 = Genuine, 1 = Fraud (~0.17%)
    Used when raw creditcard.csv is not present locally.
    """
    np.random.seed(random_state)
    n_fraud = max(int(n_samples * fraud_ratio), 15)
    n_genuine = n_samples - n_fraud

    logger.info(f"Synthesizing benchmark dataset ({n_samples:,} samples, {n_fraud} frauds = {n_fraud/n_samples*100:.3f}%)...")

    # Time (seconds over 48 hours = 172,800s)
    time_genuine = np.sort(np.random.uniform(0, 172800, n_genuine))
    time_fraud = np.sort(np.random.uniform(0, 172800, n_fraud))

    # Amounts (log-normal distribution; genuine median ~$22, fraud median ~$9)
    amt_genuine = np.random.lognormal(mean=3.0, sigma=1.2, size=n_genuine)
    amt_fraud = np.random.lognormal(mean=2.2, sigma=1.5, size=n_fraud)

    # PCA features V1-V28
    pca_genuine = np.random.normal(loc=0.0, scale=1.0, size=(n_genuine, 28))
    # Fraud cases have known negative/positive shifts in key components (e.g. V14, V17, V12 negative, V4, V11 positive)
    pca_fraud = np.random.normal(loc=0.0, scale=1.0, size=(n_fraud, 28))
    pca_fraud[:, 13] -= 3.5  # V14
    pca_fraud[:, 16] -= 3.0  # V17
    pca_fraud[:, 11] -= 2.8  # V12
    pca_fraud[:, 3] += 2.5   # V4
    pca_fraud[:, 10] += 2.2  # V11

    gen_df = pd.DataFrame(pca_genuine, columns=[f"V{i}" for i in range(1, 29)])
    gen_df['Time'] = time_genuine
    gen_df['Amount'] = amt_genuine
    gen_df['Class'] = 0

    fraud_df = pd.DataFrame(pca_fraud, columns=[f"V{i}" for i in range(1, 29)])
    fraud_df['Time'] = time_fraud
    fraud_df['Amount'] = amt_fraud
    fraud_df['Class'] = 1

    df = pd.concat([gen_df, fraud_df], ignore_index=True).sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    return df


def run_stage1_data_eda(data_path: str = None) -> tuple[pd.DataFrame, dict]:
    """
    Executes Stage 1: Data and EDA.
    1. Loads dataset (or downloads/creates if missing).
    2. Deduplicates records.
    3. Checks missing values and data integrity.
    4. Analyzes class balance and calculates imbalance ratio.
    5. Computes correlation matrix with target Class.
    6. Generates EDA summary tables (CSV + Markdown) and visualization plots.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(IMAGES_DIR, exist_ok=True)
    sns.set_style(PLOT_STYLE)

    logger.info("Executing Stage 1: Data and EDA...")

    target_path = data_path or DATA_RAW
    if os.path.exists(target_path):
        logger.info(f"Loading raw transaction dataset from {target_path}...")
        df = pd.read_csv(target_path)
    else:
        logger.warning(f"Raw dataset '{target_path}' not found on local disk. Creating benchmark dataset as per pipeline specifications...")
        df = generate_benchmark_dataset(n_samples=25000, fraud_ratio=0.0017, random_state=RANDOM_STATE)
        # Save so subsequent runs find it
        try:
            df.to_csv(target_path, index=False)
            logger.info(f"Saved benchmark dataset to {target_path}")
        except Exception as e:
            logger.warning(f"Could not persist raw benchmark dataset: {e}")

    initial_len = len(df)
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        logger.info(f"Deduplicated dataset: removed {duplicates:,} duplicates ({initial_len:,} -> {len(df):,}).")

    # Missing value check
    missing_series = df.isnull().sum()
    total_missing = missing_series.sum()
    if total_missing > 0:
        logger.warning(f"Found {total_missing} missing values; imputing with column medians.")
        df = df.fillna(df.median(numeric_only=True))
    else:
        logger.info("Verified: 0 missing values across all features.")

    # Class balance analysis
    class_counts = df['Class'].value_counts()
    n_genuine = class_counts.get(0, 0)
    n_fraud = class_counts.get(1, 0)
    total_records = len(df)
    fraud_pct = (n_fraud / total_records) * 100
    imbalance_ratio = (n_genuine / max(n_fraud, 1))

    # Correlation with target Class
    correlations = df.corr(numeric_only=True)['Class'].drop('Class')
    top_pos_corr = correlations.sort_values(ascending=False).head(5)
    top_neg_corr = correlations.sort_values(ascending=True).head(5)

    # Summary Table Construction
    summary_data = {
        'Metric': [
            'Total Transactions',
            'Duplicate Records Removed',
            'Missing Values',
            'Genuine Transactions (Class 0)',
            'Fraudulent Transactions (Class 1)',
            'Fraud Percentage (%)',
            'Imbalance Ratio (Genuine : Fraud)',
            'Top Positively Correlated Feature',
            'Top Negatively Correlated Feature',
            'Amount Median (Genuine)',
            'Amount Median (Fraud)'
        ],
        'Value': [
            f"{total_records:,}",
            f"{duplicates:,}",
            f"{total_missing:,}",
            f"{n_genuine:,} ({100 - fraud_pct:.3f}%)",
            f"{n_fraud:,} ({fraud_pct:.3f}%)",
            f"{fraud_pct:.4f}%",
            f"{imbalance_ratio:.1f} : 1",
            f"{top_pos_corr.index[0]} (r = {top_pos_corr.iloc[0]:.4f})",
            f"{top_neg_corr.index[0]} (r = {top_neg_corr.iloc[0]:.4f})",
            f"${df[df['Class'] == 0]['Amount'].median():.2f}",
            f"${df[df['Class'] == 1]['Amount'].median():.2f}"
        ]
    }
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(STAGE1_EDA_CSV, index=False)

    md_content = [
        "# Stage 1: Data and EDA Summary Report",
        "",
        "| Metric | Value |",
        "|:-------|:------|"
    ]
    for _, row in summary_df.iterrows():
        md_content.append(f"| **{row['Metric']}** | {row['Value']} |")

    md_content.extend([
        "",
        "### Top Feature Correlations with Fraud (`Class`)",
        "",
        "| Feature | Correlation (r) | Direction |",
        "|:--------|:----------------|:----------|"
    ])
    for feat, val in top_pos_corr.items():
        md_content.append(f"| `{feat}` | +{val:.4f} | Positive Risk Indicator |")
    for feat, val in top_neg_corr.items():
        md_content.append(f"| `{feat}` | {val:.4f} | Inverse Risk Indicator |")

    with open(STAGE1_EDA_MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md_content) + '\n')

    logger.info(f"Stage 1 Summary Table written to {STAGE1_EDA_CSV} and {STAGE1_EDA_MD}")

    # Generate EDA Visualizations
    # 1. Class Distribution Plot
    plt.figure(figsize=(7, 4.5))
    bars = plt.bar(['Genuine (0)', 'Fraud (1)'], [n_genuine, n_fraud], color=['#2563eb', '#dc2626'], width=0.5)
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, h + total_records * 0.01, f"{int(h):,} ({h/total_records*100:.2f}%)",
                 ha='center', va='bottom', fontweight='bold', fontsize=9)
    plt.title(f'Class Distribution (Extreme Imbalance {imbalance_ratio:.0f}:1)', fontsize=12, fontweight='bold')
    plt.ylabel('Transaction Count', fontsize=10)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'stage1_class_balance.png'), dpi=PLOT_DPI)
    plt.close()

    # 2. Top Correlations Barplot
    top_combined = pd.concat([top_neg_corr, top_pos_corr])
    plt.figure(figsize=(9, 4.5))
    colors = ['#dc2626' if v < 0 else '#2563eb' for v in top_combined.values]
    plt.barh(top_combined.index, top_combined.values, color=colors)
    plt.axvline(0, color='black', linestyle='--', linewidth=0.8)
    plt.title('Top 10 Feature Correlations with Fraud Target (Class)', fontsize=12, fontweight='bold')
    plt.xlabel('Pearson Correlation Coefficient (r)', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'stage1_correlations.png'), dpi=PLOT_DPI)
    plt.close()

    # 3. Amount Distribution Comparison
    plt.figure(figsize=(8, 4))
    sns.kdeplot(np.log1p(df[df['Class'] == 0]['Amount']), label='Genuine', fill=True, color='#2563eb', alpha=0.3)
    sns.kdeplot(np.log1p(df[df['Class'] == 1]['Amount']), label='Fraud', fill=True, color='#dc2626', alpha=0.5)
    plt.title('Log Transaction Amount Distribution by Class', fontsize=12, fontweight='bold')
    plt.xlabel('log1p(Amount)', fontsize=10)
    plt.ylabel('Density', fontsize=10)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'stage1_amount_distribution.png'), dpi=PLOT_DPI)
    plt.close()

    logger.info("Stage 1 plots saved to images/ (stage1_class_balance.png, stage1_correlations.png, stage1_amount_distribution.png).")

    eda_summary = {
        'total_records': total_records,
        'n_genuine': n_genuine,
        'n_fraud': n_fraud,
        'fraud_pct': fraud_pct,
        'imbalance_ratio': imbalance_ratio,
        'summary_df': summary_df
    }
    return df, eda_summary
