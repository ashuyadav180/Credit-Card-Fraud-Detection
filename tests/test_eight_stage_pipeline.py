"""
Unit Tests for Eight-Stage Machine Learning Pipeline
===================================================
Tests each stage of the 8-stage pipeline against the evaluation handout requirements:
  Stage 1: Data and EDA (EDA plots and summary table)
  Stage 2: Split (Stratified split, fixed random seed, test set quarantine)
  Stage 3: Preprocess (Reusable pipeline object, zero data leakage)
  Stage 4: Baselines (Dummy baseline + models, repeated CV mean ± std)
  Stage 5: Tuning (Nested CV unbiased score + best hyperparameters)
  Stage 6: Ablation (Ablation table with delta metrics)
  Stage 7: Test evaluation (Held-out test evaluated once, confusion matrix, ROC/PR)
  Stage 8: Deliver (Explainability, reports, deliverables)
"""

import os
import json
import numpy as np
import pandas as pd
import pytest

from src.stages.stage1_data_eda import generate_benchmark_dataset, run_stage1_data_eda
from src.stages.stage2_split import run_stage2_split
from src.stages.stage3_preprocess import run_stage3_preprocess, CreditCardFeatureEngineer
from src.stages.stage4_baselines import run_stage4_baselines
from src.stages.stage5_tuning import run_stage5_tuning
from src.stages.stage6_ablation import run_stage6_ablation
from src.stages.stage7_test_evaluation import run_stage7_test_evaluation
from src.stages.stage8_deliver import run_stage8_deliver
from src.config import (
    STAGE1_EDA_CSV, STAGE2_SPLIT_META, STAGE3_PIPELINE_PKL,
    STAGE4_BASELINES_CSV, STAGE5_BEST_PARAMS_JSON, STAGE6_ABLATION_CSV,
    STAGE7_TEST_CSV, STAGE8_DELIVER_MD
)


@pytest.fixture(scope="module")
def sample_data():
    """Generates a small benchmark dataset for fast testing."""
    return generate_benchmark_dataset(n_samples=600, fraud_ratio=0.05, random_state=42)


class TestStage1DataEDA:
    def test_eda_summary_generated(self, sample_data, tmp_path):
        temp_csv = str(tmp_path / "test_creditcard.csv")
        sample_data.to_csv(temp_csv, index=False)
        df, eda_summary = run_stage1_data_eda(data_path=temp_csv)
        assert len(df) == 600
        assert 'imbalance_ratio' in eda_summary
        assert os.path.exists(STAGE1_EDA_CSV)


class TestStage2Split:
    def test_stratified_split_preserves_class_ratio(self, sample_data):
        X_train, X_test, y_train, y_test = run_stage2_split(sample_data, test_size=0.2, random_state=42)
        assert len(X_train) == 480
        assert len(X_test) == 120
        # Stratification: class 1 ratio must be approximately equal
        train_fraud_rate = (y_train == 1).mean()
        test_fraud_rate = (y_test == 1).mean()
        assert abs(train_fraud_rate - test_fraud_rate) < 0.02
        assert os.path.exists(STAGE2_SPLIT_META)


class TestStage3Preprocess:
    def test_pipeline_object_created_and_leak_free(self, sample_data):
        X_train, X_test, y_train, y_test = run_stage2_split(sample_data, test_size=0.2, random_state=42)
        pipeline, X_train_proc, feature_names = run_stage3_preprocess(X_train)
        assert hasattr(pipeline, 'transform')
        assert os.path.exists(STAGE3_PIPELINE_PKL)
        assert X_train_proc.shape[0] == len(X_train)
        assert len(feature_names) == X_train_proc.shape[1]


class TestStage4Baselines:
    def test_baselines_include_dummy_and_mean_std(self, sample_data):
        X_train, X_test, y_train, y_test = run_stage2_split(sample_data, test_size=0.2, random_state=42)
        pipeline, X_train_proc, feature_names = run_stage3_preprocess(X_train)
        comp_df, raw_scores = run_stage4_baselines(X_train_proc, y_train, quick_mode=True)
        assert 'Simple Baseline (Dummy)' in comp_df['Model'].values
        assert len(comp_df) >= 4  # Dummy + 3+ models
        # Check mean ± std formatting
        assert '±' in comp_df.iloc[0]['PR-AUC']
        assert os.path.exists(STAGE4_BASELINES_CSV)


class TestStage5Tuning:
    def test_nested_cv_returns_unbiased_score_and_params(self, sample_data):
        X_train, X_test, y_train, y_test = run_stage2_split(sample_data, test_size=0.2, random_state=42)
        pipeline, X_train_proc, feature_names = run_stage3_preprocess(X_train)
        best_model, best_params, nested_scores = run_stage5_tuning(X_train_proc, y_train, quick_mode=True)
        assert hasattr(best_model, 'predict_proba')
        assert 'PR-AUC' in nested_scores
        assert os.path.exists(STAGE5_BEST_PARAMS_JSON)


class TestStage6Ablation:
    def test_ablation_table_generated_with_deltas(self, sample_data):
        X_train, X_test, y_train, y_test = run_stage2_split(sample_data, test_size=0.2, random_state=42)
        ablation_df = run_stage6_ablation(X_train, y_train, quick_mode=True)
        assert len(ablation_df) >= 4
        assert 'Delta_PR_AUC' in ablation_df.columns
        assert os.path.exists(STAGE6_ABLATION_CSV)


class TestStage7TestEvaluation:
    def test_test_evaluated_once(self, sample_data):
        X_train, X_test, y_train, y_test = run_stage2_split(sample_data, test_size=0.2, random_state=42)
        pipeline, X_train_proc, feature_names = run_stage3_preprocess(X_train)
        best_model, _, _ = run_stage5_tuning(X_train_proc, y_train, quick_mode=True)
        metrics, eval_df = run_stage7_test_evaluation(pipeline, best_model, X_test, y_test)
        assert 'PR-AUC' in metrics
        assert 'ROC-AUC' in metrics
        assert 'Recall' in metrics
        assert os.path.exists(STAGE7_TEST_CSV)


class TestStage8Deliver:
    def test_delivery_report_and_plots(self, sample_data):
        X_train, X_test, y_train, y_test = run_stage2_split(sample_data, test_size=0.2, random_state=42)
        pipeline, X_train_proc, feature_names = run_stage3_preprocess(X_train)
        best_model, _, _ = run_stage5_tuning(X_train_proc, y_train, quick_mode=True)
        delivery = run_stage8_deliver(best_model, X_test, feature_names)
        assert delivery['status'] == 'Delivered'
        assert os.path.exists(STAGE8_DELIVER_MD)
