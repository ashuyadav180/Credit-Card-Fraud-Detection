"""
Eight-Stage Machine Learning Pipeline Package
=============================================
Strictly implements the IEEE paper specification and enterprise production standards:
  Stage 1: Data and EDA (EDA plots, summary table, missing values, class balance, correlations)
  Stage 2: Split (Stratified train/test split, fixed split with random seed, untouched test set)
  Stage 3: Preprocess (Imputation, scaling, encoding inside reusable Pipeline, zero leakage)
  Stage 4: Baselines (Train 3+ models plus simple baseline, repeated stratified CV, mean ± std)
  Stage 5: Tuning (GridSearch / Optuna with nested cross-validation, best params, nested-CV score)
  Stage 6: Ablation (Remove one component at a time, measure change, ablation table)
  Stage 7: Test evaluation (Evaluate once on held-out test set, metrics, confusion matrix, ROC/PR)
  Stage 8: Deliver (Explainability with SHAP, repo structure, README, demo app)

Rule: Stages 1 to 6 use ONLY training data. Held-out test set is used ONCE at Stage 7.
"""

from src.stages.stage1_data_eda import run_stage1_data_eda
from src.stages.stage2_split import run_stage2_split
from src.stages.stage3_preprocess import run_stage3_preprocess, CreditCardFeatureEngineer
from src.stages.stage4_baselines import run_stage4_baselines
from src.stages.stage5_tuning import run_stage5_tuning
from src.stages.stage6_ablation import run_stage6_ablation
from src.stages.stage7_test_evaluation import run_stage7_test_evaluation
from src.stages.stage8_deliver import run_stage8_deliver
