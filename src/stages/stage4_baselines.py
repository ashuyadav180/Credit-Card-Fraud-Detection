"""
Stage 4: Baselines
==================
Key Task: Train 3+ models plus a simple baseline; repeated stratified CV
Output:   Comparison table (mean ± std)
Component: Model building

Rule:
Evaluated on training data (X_train) using Repeated Stratified K-Fold CV.
Includes a simple baseline (DummyClassifier) plus at least 3 distinct models.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, fbeta_score,
    roc_auc_score, average_precision_score, matthews_corrcoef
)

from src.config import (
    REPORTS_DIR, IMAGES_DIR, RANDOM_STATE, CV_FOLDS, CV_REPEATS,
    STAGE4_BASELINES_CSV, STAGE4_BASELINES_MD, PLOT_DPI, PLOT_STYLE
)
from src.logging_config import get_logger

logger = get_logger('stage4_baselines')


def run_stage4_baselines(X_train_proc: np.ndarray, y_train: pd.Series, quick_mode: bool = False) -> tuple[pd.DataFrame, dict]:
    """
    Executes Stage 4: Baseline Models & Repeated Stratified Cross-Validation.
    Trains:
      1. Simple Baseline: DummyClassifier (prior majority baseline)
      2. Model 1: Logistic Regression (class_weight='balanced')
      3. Model 2: Decision Tree (class_weight='balanced')
      4. Model 3: Random Forest Classifier (class_weight='balanced')
      5. Model 4: HistGradientBoosting (gradient-boosted trees)
    Evaluates with Repeated Stratified K-Fold CV (5 folds × 3 repeats = 15 iterations).
    Produces comparison table with mean ± std for every metric.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(IMAGES_DIR, exist_ok=True)
    sns.set_style(PLOT_STYLE)

    n_folds = 3 if quick_mode else CV_FOLDS
    n_repeats = 1 if quick_mode else CV_REPEATS

    logger.info(f"Executing Stage 4: Baselines ({n_folds} folds × {n_repeats} repeats = {n_folds*n_repeats} evaluations)...")

    # Candidate Baseline Models
    models = {
        'Simple Baseline (Dummy)': DummyClassifier(strategy='prior', random_state=RANDOM_STATE),
        'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=RANDOM_STATE),
        'Decision Tree': DecisionTreeClassifier(class_weight='balanced', max_depth=8, random_state=RANDOM_STATE),
        'Random Forest': RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1),
        'HistGradientBoosting': HistGradientBoostingClassifier(max_iter=100, random_state=RANDOM_STATE)
    }

    rskf = RepeatedStratifiedKFold(n_splits=n_folds, n_repeats=n_repeats, random_state=RANDOM_STATE)
    y_arr = np.array(y_train)

    benchmark_rows = []
    raw_fold_scores = {}

    for name, clf in models.items():
        logger.info(f"  Evaluating {name}...")
        fold_acc, fold_prec, fold_rec = [], [], []
        fold_f1, fold_f2, fold_roc, fold_pr, fold_mcc = [], [], [], [], []

        for train_idx, val_idx in rskf.split(X_train_proc, y_arr):
            X_tr, y_tr = X_train_proc[train_idx], y_arr[train_idx]
            X_va, y_va = X_train_proc[val_idx], y_arr[val_idx]

            clf.fit(X_tr, y_tr)
            y_pred = clf.predict(X_va)

            if hasattr(clf, 'predict_proba'):
                y_proba = clf.predict_proba(X_va)[:, 1]
            else:
                y_proba = y_pred.astype(float)

            fold_acc.append(accuracy_score(y_va, y_pred))
            fold_prec.append(precision_score(y_va, y_pred, zero_division=0))
            fold_rec.append(recall_score(y_va, y_pred, zero_division=0))
            fold_f1.append(f1_score(y_va, y_pred, zero_division=0))
            fold_f2.append(fbeta_score(y_va, y_pred, beta=2, zero_division=0))
            fold_roc.append(roc_auc_score(y_va, y_proba) if len(np.unique(y_va)) > 1 else 0.5)
            fold_pr.append(average_precision_score(y_va, y_proba) if len(np.unique(y_va)) > 1 else 0.0)
            fold_mcc.append(matthews_corrcoef(y_va, y_pred))

        raw_fold_scores[name] = {
            'PR-AUC': fold_pr, 'ROC-AUC': fold_roc, 'F1': fold_f1, 'Recall': fold_rec
        }

        row = {
            'Model': name,
            'PR-AUC': f"{np.mean(fold_pr):.4f} ± {np.std(fold_pr):.4f}",
            'ROC-AUC': f"{np.mean(fold_roc):.4f} ± {np.std(fold_roc):.4f}",
            'F1-Score': f"{np.mean(fold_f1):.4f} ± {np.std(fold_f1):.4f}",
            'F2-Score': f"{np.mean(fold_f2):.4f} ± {np.std(fold_f2):.4f}",
            'Recall': f"{np.mean(fold_rec):.4f} ± {np.std(fold_rec):.4f}",
            'Precision': f"{np.mean(fold_prec):.4f} ± {np.std(fold_prec):.4f}",
            'Accuracy': f"{np.mean(fold_acc):.4f} ± {np.std(fold_acc):.4f}",
            'MCC': f"{np.mean(fold_mcc):.4f} ± {np.std(fold_mcc):.4f}",
            # Numeric for sorting
            'PR_AUC_Mean': float(np.mean(fold_pr)),
            'ROC_AUC_Mean': float(np.mean(fold_roc))
        }
        benchmark_rows.append(row)

    comparison_df = pd.DataFrame(benchmark_rows).sort_values('PR_AUC_Mean', ascending=False).reset_index(drop=True)
    comparison_df.to_csv(STAGE4_BASELINES_CSV, index=False)

    # Markdown Table
    md_lines = [
        "# Stage 4: Baseline Models Repeated Stratified Cross-Validation",
        f"**Validation Scheme**: Repeated Stratified K-Fold ({n_folds} folds × {n_repeats} repeats = {n_folds*n_repeats} evaluations)",
        "",
        "| Model | PR-AUC (mean ± std) | ROC-AUC (mean ± std) | F1-Score (mean ± std) | Recall (mean ± std) | Precision (mean ± std) | MCC (mean ± std) |",
        "|:------|:-------------------|:---------------------|:----------------------|:--------------------|:-----------------------|:-----------------|"
    ]
    for _, r in comparison_df.iterrows():
        md_lines.append(
            f"| **{r['Model']}** | {r['PR-AUC']} | {r['ROC-AUC']} | {r['F1-Score']} | {r['Recall']} | {r['Precision']} | {r['MCC']} |"
        )

    with open(STAGE4_BASELINES_MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md_lines) + '\n')

    # Visual Plot: Bar chart with error bars
    plt.figure(figsize=(10, 5))
    plot_df = comparison_df[comparison_df['Model'] != 'Simple Baseline (Dummy)'].copy()
    names = plot_df['Model'].tolist()
    pr_means = [float(x.split(' ± ')[0]) for x in plot_df['PR-AUC']]
    pr_stds = [float(x.split(' ± ')[1]) for x in plot_df['PR-AUC']]
    roc_means = [float(x.split(' ± ')[0]) for x in plot_df['ROC-AUC']]
    roc_stds = [float(x.split(' ± ')[1]) for x in plot_df['ROC-AUC']]

    x = np.arange(len(names))
    width = 0.35

    plt.bar(x - width/2, pr_means, width, yerr=pr_stds, label='PR-AUC (Primary)', color='#2563eb', capsize=4)
    plt.bar(x + width/2, roc_means, width, yerr=roc_stds, label='ROC-AUC', color='#10b981', capsize=4)

    plt.ylabel('Score (mean ± std)', fontsize=11)
    plt.title('Baseline Model Performance Comparison (Repeated Stratified CV)', fontsize=13, fontweight='bold')
    plt.xticks(x, names, rotation=15, ha='right', fontsize=9)
    plt.ylim(0.0, 1.05)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'stage4_baseline_comparison.png'), dpi=PLOT_DPI)
    plt.close()

    logger.info(f"Stage 4 Comparison Table written to {STAGE4_BASELINES_CSV} and {STAGE4_BASELINES_MD}")
    logger.info(f"Best baseline by PR-AUC: {comparison_df.iloc[0]['Model']} ({comparison_df.iloc[0]['PR-AUC']})")

    return comparison_df, raw_fold_scores
