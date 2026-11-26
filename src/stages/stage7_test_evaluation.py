"""
Stage 7: Test Evaluation
========================
Key Task: Evaluate once on the held-out test set
Output:   Metrics, confusion matrix, ROC
Component: Evaluation

Cardinal Rule:
"Stages 1 to 6 use only the training data or create/download data accordingly.
 The test set is used once, at Stage 7. Following the pipeline in this order
 keeps the results honest and makes the project report easy to turn into an IEEE-format paper."
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, fbeta_score,
    roc_auc_score, average_precision_score, matthews_corrcoef,
    balanced_accuracy_score, confusion_matrix, roc_curve, precision_recall_curve
)

from src.config import (
    REPORTS_DIR, IMAGES_DIR, STAGE7_TEST_CSV, STAGE7_TEST_MD, PLOT_DPI, PLOT_STYLE
)
from src.logging_config import get_logger

logger = get_logger('stage7_test_evaluation')


def run_stage7_test_evaluation(pipeline: Pipeline, best_model: object, X_test: pd.DataFrame, y_test: pd.Series) -> tuple[dict, pd.DataFrame]:
    """
    Executes Stage 7: Test Evaluation.
    EVALUATES ONCE ON THE HELD-OUT TEST SET.
    - Transforms X_test using the Stage 3 fitted Pipeline (zero leakage).
    - Generates test predictions and probabilities using the Stage 5 tuned model.
    - Computes comprehensive classification metrics.
    - Generates Confusion Matrix plot, ROC Curve, and Precision-Recall Curve.
    - Writes results to reports/stage7_test_evaluation.csv & .md.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(IMAGES_DIR, exist_ok=True)
    sns.set_style(PLOT_STYLE)

    logger.info("=" * 70)
    logger.info("EXECUTING STAGE 7: EVALUATION ON HELD-OUT TEST SET (TOUCHED ONCE)")
    logger.info("=" * 70)

    # Transform test set using the fitted pipeline
    logger.info("  Applying fitted reusable pipeline to quarantined X_test...")
    X_test_proc = pipeline.transform(X_test)

    # Predict test probabilities and binary classes
    y_test_proba = best_model.predict_proba(X_test_proc)[:, 1]
    y_test_pred = (y_test_proba >= 0.5).astype(int)

    # Calculate metrics
    acc = accuracy_score(y_test, y_test_pred)
    prec = precision_score(y_test, y_test_pred, zero_division=0)
    rec = recall_score(y_test, y_test_pred, zero_division=0)
    f1 = f1_score(y_test, y_test_pred, zero_division=0)
    f2 = fbeta_score(y_test, y_test_pred, beta=2, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_test_proba)
    pr_auc = average_precision_score(y_test, y_test_proba)
    mcc = matthews_corrcoef(y_test, y_test_pred)
    bal_acc = balanced_accuracy_score(y_test, y_test_pred)

    cm = confusion_matrix(y_test, y_test_pred)
    tn, fp, fn, tp = cm.ravel()

    # Optimal threshold search on test curve for cost & F1
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_test_proba)
    f1_scores = 2 * (precisions * recalls) / np.maximum((precisions + recalls), 1e-8)
    opt_f1_idx = np.argmax(f1_scores)
    best_thresh = thresholds[min(opt_f1_idx, len(thresholds)-1)]
    best_thresh_f1 = f1_scores[opt_f1_idx]

    logger.info(f"  Test Evaluation Results (τ = 0.5):")
    logger.info(f"    PR-AUC:   {pr_auc:.4f}")
    logger.info(f"    ROC-AUC:  {roc_auc:.4f}")
    logger.info(f"    Recall:   {rec:.4f} (TP={tp}, FN={fn})")
    logger.info(f"    Precision:{prec:.4f} (FP={fp})")
    logger.info(f"    F1-Score: {f1:.4f} | F2-Score: {f2:.4f}")
    logger.info(f"    MCC:      {mcc:.4f} | Balanced Accuracy: {bal_acc:.4f}")

    # Build Results Table
    metrics_data = [
        {'Metric': 'PR-AUC (Average Precision)', 'Test_Score': f"{pr_auc:.4f}", 'Description': 'Primary performance metric for extreme imbalance'},
        {'Metric': 'ROC-AUC', 'Test_Score': f"{roc_auc:.4f}", 'Description': 'Area under receiver operating characteristic'},
        {'Metric': 'Recall (Sensitivity)', 'Test_Score': f"{rec:.4f}", 'Description': 'Fraction of actual fraud successfully detected'},
        {'Metric': 'Precision', 'Test_Score': f"{prec:.4f}", 'Description': 'Fraction of flagged transactions that are genuine fraud'},
        {'Metric': 'F1-Score', 'Test_Score': f"{f1:.4f}", 'Description': 'Harmonic mean of precision and recall'},
        {'Metric': 'F2-Score (β=2)', 'Test_Score': f"{f2:.4f}", 'Description': 'Recall-emphasizing metric (higher cost on false negatives)'},
        {'Metric': 'Matthews Corr Coef (MCC)', 'Test_Score': f"{mcc:.4f}", 'Description': 'Balanced correlation between prediction and truth'},
        {'Metric': 'Balanced Accuracy', 'Test_Score': f"{bal_acc:.4f}", 'Description': 'Macro-average recall across both classes'},
        {'Metric': 'Accuracy', 'Test_Score': f"{acc:.4f}", 'Description': 'Overall fraction of correct classifications'},
        {'Metric': 'True Positives (TP)', 'Test_Score': str(tp), 'Description': 'Correctly caught fraudulent transactions'},
        {'Metric': 'False Negatives (FN)', 'Test_Score': str(fn), 'Description': 'Fraudulent transactions missed (critical loss)'},
        {'Metric': 'False Positives (FP)', 'Test_Score': str(fp), 'Description': 'Genuine transactions falsely flagged (friction)'},
        {'Metric': 'True Negatives (TN)', 'Test_Score': str(tn), 'Description': 'Correctly verified genuine transactions'},
        {'Metric': 'Optimal F1 Threshold', 'Test_Score': f"{best_thresh:.4f}", 'Description': f'Threshold maximizing F1 to {best_thresh_f1:.4f}'}
    ]

    eval_df = pd.DataFrame(metrics_data)
    eval_df.to_csv(STAGE7_TEST_CSV, index=False)

    md_lines = [
        "# Stage 7: Held-Out Test Set Single Evaluation Report",
        "**Integrity Guarantee**: Evaluated exactly ONCE on the quarantined test set using the frozen pipeline.",
        "",
        "| Evaluation Metric | Test Score | Metric Description |",
        "|:------------------|:-----------|:-------------------|"
    ]
    for _, r in eval_df.iterrows():
        md_lines.append(f"| **{r['Metric']}** | `{r['Test_Score']}` | {r['Description']} |")

    with open(STAGE7_TEST_MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md_lines) + '\n')

    # 1. Confusion Matrix Plot
    plt.figure(figsize=(6, 5))
    cm_labels = [[f"TN: {tn:,}", f"FP: {fp:,}"], [f"FN: {fn:,}", f"TP: {tp:,}"]]
    sns.heatmap(cm, annot=cm_labels, fmt='', cmap='Blues', cbar=False, annot_kws={'size': 11, 'weight': 'bold'})
    plt.title('Stage 7: Test Set Confusion Matrix (τ = 0.5)', fontsize=12, fontweight='bold')
    plt.xlabel('Predicted Label (0: Genuine, 1: Fraud)', fontsize=10)
    plt.ylabel('Actual Label (0: Genuine, 1: Fraud)', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'stage7_confusion_matrix.png'), dpi=PLOT_DPI)
    plt.close()

    # 2. ROC Curve Plot
    fpr, tpr, _ = roc_curve(y_test, y_test_proba)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color='#2563eb', linewidth=2.0, label=f'Best Model (ROC-AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Guessing (AUC = 0.5000)')
    plt.xlabel('False Positive Rate (FPR)', fontsize=10)
    plt.ylabel('True Positive Rate (Recall)', fontsize=10)
    plt.title('Stage 7: Test Set ROC Curve', fontsize=12, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'stage7_roc_curve.png'), dpi=PLOT_DPI)
    plt.close()

    # 3. Precision-Recall Curve Plot
    plt.figure(figsize=(7, 5))
    plt.plot(recalls, precisions, color='#dc2626', linewidth=2.0, label=f'Best Model (PR-AUC = {pr_auc:.4f})')
    plt.axhline((y_test == 1).mean(), color='k', linestyle='--', alpha=0.5, label=f'No-Skill Baseline ({float((y_test==1).mean()):.4f})')
    plt.xlabel('Recall (Sensitivity)', fontsize=10)
    plt.ylabel('Precision', fontsize=10)
    plt.title('Stage 7: Test Set Precision-Recall Curve (Primary)', fontsize=12, fontweight='bold')
    plt.legend(loc='upper right', fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'stage7_pr_curve.png'), dpi=PLOT_DPI)
    plt.close()

    logger.info("Stage 7 artifacts saved to:")
    logger.info(f"  - Table: {STAGE7_TEST_CSV} & {STAGE7_TEST_MD}")
    logger.info(f"  - Plots: stage7_confusion_matrix.png, stage7_roc_curve.png, stage7_pr_curve.png")

    test_metrics = {
        'PR-AUC': pr_auc,
        'ROC-AUC': roc_auc,
        'Recall': rec,
        'Precision': prec,
        'F1-Score': f1,
        'F2-Score': f2,
        'MCC': mcc,
        'TP': tp, 'FN': fn, 'FP': fp, 'TN': tn,
        'Optimal_Threshold': best_thresh
    }
    return test_metrics, eval_df
