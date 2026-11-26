"""
Stage 5: Tuning
===============
Key Task: GridSearch or Optuna with nested cross-validation
Output:   Best parameters, nested-CV score
Component: Tuning and validation

Rule:
Nested CV consists of:
  - Outer Loop: Stratified K-Fold to evaluate unbiased model generalization error
  - Inner Loop: Hyperparameter optimization (GridSearch / Optuna) on each outer training fold
  - Refit: Train final champion model on full training set using best parameters
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, recall_score

from src.config import (
    REPORTS_DIR, MODELS_DIR, RANDOM_STATE,
    STAGE5_BEST_PARAMS_JSON, STAGE5_NESTED_CV_CSV, STAGE5_TUNED_MODEL_PKL
)
from src.logging_config import get_logger

logger = get_logger('stage5_tuning')


def run_stage5_tuning(X_train_proc: np.ndarray, y_train: pd.Series, quick_mode: bool = False) -> tuple[object, dict, dict]:
    """
    Executes Stage 5: Hyperparameter Tuning with Nested Cross-Validation.
    Champion Architecture: Random Forest Classifier (or Gradient Boosting).
    Outer CV: 5 Folds (3 Folds if quick_mode)
    Inner CV: 3 Folds GridSearchCV
    Saves:
      - Best parameters to reports/stage5_best_params.json
      - Nested CV results to reports/stage5_nested_cv_results.csv & .md
      - Tuned model to models/stage5_tuned_best_model.pkl
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    outer_folds = 3 if quick_mode else 5
    inner_folds = 2 if quick_mode else 3

    logger.info(f"Executing Stage 5: Nested Cross-Validation (Outer: {outer_folds}-fold, Inner: {inner_folds}-fold)...")

    # Hyperparameter Search Space
    if quick_mode:
        param_grid = {
            'n_estimators': [50, 100],
            'max_depth': [6, 10],
            'min_samples_split': [2, 5]
        }
    else:
        param_grid = {
            'n_estimators': [100, 150],
            'max_depth': [8, 12, None],
            'min_samples_split': [2, 5],
            'class_weight': ['balanced', 'balanced_subsample']
        }

    outer_cv = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=RANDOM_STATE)
    y_arr = np.array(y_train)

    outer_pr_scores = []
    outer_roc_scores = []
    outer_f1_scores = []
    outer_rec_scores = []
    best_params_per_fold = []

    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X_train_proc, y_arr), 1):
        logger.info(f"  [Outer Fold {fold_idx}/{outer_folds}] Optimizing hyperparameters on inner folds...")
        X_out_tr, y_out_tr = X_train_proc[train_idx], y_arr[train_idx]
        X_out_te, y_out_te = X_train_proc[test_idx], y_arr[test_idx]

        inner_cv = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=RANDOM_STATE)
        base_rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)

        grid_search = GridSearchCV(
            estimator=base_rf,
            param_grid=param_grid,
            cv=inner_cv,
            scoring='average_precision',
            n_jobs=-1
        )
        grid_search.fit(X_out_tr, y_out_tr)

        best_params_per_fold.append(grid_search.best_params_)
        best_inner_model = grid_search.best_estimator_

        # Evaluate on the unseen outer fold
        y_out_proba = best_inner_model.predict_proba(X_out_te)[:, 1]
        y_out_pred = best_inner_model.predict(X_out_te)

        outer_pr = average_precision_score(y_out_te, y_out_proba)
        outer_roc = roc_auc_score(y_out_te, y_out_proba)
        outer_f1 = f1_score(y_out_te, y_out_pred, zero_division=0)
        outer_rec = recall_score(y_out_te, y_out_pred, zero_division=0)

        outer_pr_scores.append(outer_pr)
        outer_roc_scores.append(outer_roc)
        outer_f1_scores.append(outer_f1)
        outer_rec_scores.append(outer_rec)

        logger.info(f"    Fold {fold_idx} Outer Score: PR-AUC={outer_pr:.4f}, ROC-AUC={outer_roc:.4f}, F1={outer_f1:.4f}")

    # Compute Unbiased Nested-CV Score
    nested_cv_scores = {
        'PR-AUC': {
            'mean': float(np.mean(outer_pr_scores)),
            'std': float(np.std(outer_pr_scores)),
            'formatted': f"{np.mean(outer_pr_scores):.4f} ± {np.std(outer_pr_scores):.4f}"
        },
        'ROC-AUC': {
            'mean': float(np.mean(outer_roc_scores)),
            'std': float(np.std(outer_roc_scores)),
            'formatted': f"{np.mean(outer_roc_scores):.4f} ± {np.std(outer_roc_scores):.4f}"
        },
        'F1-Score': {
            'mean': float(np.mean(outer_f1_scores)),
            'std': float(np.std(outer_f1_scores)),
            'formatted': f"{np.mean(outer_f1_scores):.4f} ± {np.std(outer_f1_scores):.4f}"
        },
        'Recall': {
            'mean': float(np.mean(outer_rec_scores)),
            'std': float(np.std(outer_rec_scores)),
            'formatted': f"{np.mean(outer_rec_scores):.4f} ± {np.std(outer_rec_scores):.4f}"
        }
    }

    # Final Hyperparameter Selection across entire X_train
    logger.info("  Running final parameter search on full training data...")
    final_search = GridSearchCV(
        estimator=RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        param_grid=param_grid,
        cv=inner_folds,
        scoring='average_precision',
        n_jobs=-1
    )
    final_search.fit(X_train_proc, y_arr)
    best_params = final_search.best_params_
    best_model = final_search.best_estimator_

    # Save artifacts
    with open(STAGE5_BEST_PARAMS_JSON, 'w', encoding='utf-8') as f:
        json.dump(best_params, f, indent=4)

    results_table = pd.DataFrame([
        {'Metric': 'PR-AUC (Unbiased Nested CV)', 'Score': nested_cv_scores['PR-AUC']['formatted']},
        {'Metric': 'ROC-AUC (Unbiased Nested CV)', 'Score': nested_cv_scores['ROC-AUC']['formatted']},
        {'Metric': 'F1-Score (Unbiased Nested CV)', 'Score': nested_cv_scores['F1-Score']['formatted']},
        {'Metric': 'Recall (Unbiased Nested CV)', 'Score': nested_cv_scores['Recall']['formatted']},
        {'Metric': 'Outer CV Folds', 'Score': str(outer_folds)},
        {'Metric': 'Inner CV Folds', 'Score': str(inner_folds)},
        {'Metric': 'Selected Estimator', 'Score': 'RandomForestClassifier'}
    ])
    results_table.to_csv(STAGE5_NESTED_CV_CSV, index=False)

    md_lines = [
        "# Stage 5: Hyperparameter Tuning with Nested Cross-Validation",
        f"**Validation Protocol**: {outer_folds}-Fold Outer Stratified CV (Generalization Estimation) × {inner_folds}-Fold Inner CV (Hyperparameter Optimization)",
        "",
        "### Unbiased Nested-CV Performance",
        "",
        "| Metric | Unbiased Nested-CV Score (mean ± std) |",
        "|:-------|:-------------------------------------|"
    ]
    for _, r in results_table.iterrows():
        md_lines.append(f"| **{r['Metric']}** | {r['Score']} |")

    md_lines.extend([
        "",
        "### Selected Best Hyperparameters",
        "```json",
        json.dumps(best_params, indent=2),
        "```"
    ])

    md_path = STAGE5_NESTED_CV_CSV.replace('.csv', '.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md_lines) + '\n')

    joblib.dump(best_model, STAGE5_TUNED_MODEL_PKL)
    # Also save as best_fraud_model for legacy compatibility
    joblib.dump(best_model, os.path.join(MODELS_DIR, 'best_fraud_model.pkl'))

    logger.info(f"Stage 5 complete. Best Parameters: {best_params}")
    logger.info(f"Unbiased Nested-CV PR-AUC: {nested_cv_scores['PR-AUC']['formatted']}")
    logger.info(f"Saved tuned model to {STAGE5_TUNED_MODEL_PKL}")

    return best_model, best_params, nested_cv_scores
