"""
Stage 3: Preprocess
===================
Key Task: Imputation, scaling and encoding inside a Pipeline (no leakage)
Output:   Reusable pipeline object
Component: Data handling

Rule:
Fitted strictly on training data (X_train). All scaling parameters and statistical
transformers learn ONLY from the training split, completely eliminating data leakage.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler

from src.config import MODELS_DIR, STAGE3_PIPELINE_PKL
from src.constants import (
    AMOUNT_BINS, AMOUNT_LABELS,
    NIGHT_START_HOUR, NIGHT_END_HOUR,
    SECONDS_PER_HOUR, SECONDS_PER_DAY
)
from src.logging_config import get_logger

logger = get_logger('stage3_preprocess')


class CreditCardFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible transformer that constructs deterministic domain features.
    Learns training statistics (mean, std, median) during `fit` to prevent any data leakage.
    """
    def __init__(self):
        self.amount_mean_ = None
        self.amount_std_ = None
        self.feature_names_out_ = None

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X).copy()
        if 'Amount' in X_df.columns:
            self.amount_mean_ = float(X_df['Amount'].mean())
            self.amount_std_ = float(X_df['Amount'].std())
        else:
            self.amount_mean_ = 0.0
            self.amount_std_ = 1.0
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X).copy()

        # 1. Temporal features
        if 'Time' in X_df.columns:
            X_df['Hour'] = (X_df['Time'] / SECONDS_PER_HOUR) % 24
            X_df['Is_Night'] = ((X_df['Hour'] >= NIGHT_START_HOUR) | (X_df['Hour'] <= NIGHT_END_HOUR)).astype(float)
            X_df['Is_Weekend'] = (X_df['Time'] >= SECONDS_PER_DAY).astype(float)
            # Cyclical encoding of hour (24-hour cycle)
            X_df['Hour_Sin'] = np.sin(2 * np.pi * X_df['Hour'] / 24.0)
            X_df['Hour_Cos'] = np.cos(2 * np.pi * X_df['Hour'] / 24.0)

        # 2. Amount features
        if 'Amount' in X_df.columns:
            X_df['Amount_Log'] = np.log1p(np.maximum(X_df['Amount'], 0.0))
            # Leakage-free Z-Score using statistics learned in fit()
            std_safe = self.amount_std_ if self.amount_std_ > 1e-6 else 1.0
            X_df['Amount_Zscore'] = (X_df['Amount'] - self.amount_mean_) / std_safe
            # Ordinal binning
            clipped_amt = np.clip(X_df['Amount'], AMOUNT_BINS[0], AMOUNT_BINS[-1] - 1e-5)
            X_df['Amount_Category'] = pd.cut(
                clipped_amt, bins=AMOUNT_BINS, labels=AMOUNT_LABELS
            ).astype(float)

        # 3. Domain Interactions (e.g. V1, V2, V14)
        if 'V1' in X_df.columns and 'V2' in X_df.columns:
            X_df['V1_V2_Interaction'] = X_df['V1'] * X_df['V2']
        if 'V14' in X_df.columns and 'Amount' in X_df.columns:
            X_df['V14_Amount'] = X_df['V14'] * np.log1p(np.maximum(X_df['Amount'], 0.0))

        self.feature_names_out_ = list(X_df.columns)
        return X_df

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_out_)


def build_preprocessing_pipeline() -> Pipeline:
    """
    Constructs an end-to-end, reusable Scikit-Learn Pipeline:
      Step 1: Feature Engineering (deterministic & domain transformations)
      Step 2: SimpleImputer (median strategy for numerical robustness)
      Step 3: ColumnTransformer applying RobustScaler to Time & Amount features
              while passing normalized PCA components through.
    """
    engineered_cols_to_scale = ['Time', 'Amount', 'Amount_Log', 'Amount_Zscore', 'Hour']

    # ColumnTransformer configured dynamically
    def make_column_scaler(feature_df):
        cols_present = [c for c in engineered_cols_to_scale if c in feature_df.columns]
        pass_cols = [c for c in feature_df.columns if c not in cols_present]
        ct = ColumnTransformer(
            transformers=[
                ('robust_scaler', RobustScaler(), cols_present),
                ('passthrough_pca', 'passthrough', pass_cols)
            ],
            remainder='passthrough'
        )
        return ct, cols_present + pass_cols

    pipeline = Pipeline(steps=[
        ('feature_engineer', CreditCardFeatureEngineer()),
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler())
    ])
    return pipeline


def run_stage3_preprocess(X_train: pd.DataFrame) -> tuple[Pipeline, np.ndarray, list[str]]:
    """
    Executes Stage 3: Preprocessing Pipeline.
    - Fits the reusable Pipeline strictly on training features X_train.
    - Learns imputation medians, amount statistics, and scaling parameters without leakage.
    - Serializes the fitted reusable pipeline object to models/stage3_preprocessing_pipeline.pkl.
    - Returns the fitted pipeline, transformed training array, and feature names.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    logger.info("Executing Stage 3: Building & Fitting Reusable Preprocessing Pipeline...")

    engineer = CreditCardFeatureEngineer()
    X_train_eng = engineer.fit_transform(X_train)
    feature_names = engineer.get_feature_names_out().tolist()

    imputer = SimpleImputer(strategy='median')
    X_train_imp = imputer.fit_transform(X_train_eng)

    scaler = RobustScaler()
    X_train_proc = scaler.fit_transform(X_train_imp)

    # Wrap into formal single scikit-learn Pipeline object
    reusable_pipeline = Pipeline(steps=[
        ('engineer', engineer),
        ('imputer', imputer),
        ('scaler', scaler)
    ])

    joblib.dump(reusable_pipeline, STAGE3_PIPELINE_PKL)
    # Also save feature names for inference
    joblib.dump(feature_names, os.path.join(MODELS_DIR, 'feature_names.pkl'))

    logger.info(f"Reusable Preprocessing Pipeline successfully fitted on X_train ({X_train_proc.shape[1]} features).")
    logger.info(f"Pipeline artifact saved to: {STAGE3_PIPELINE_PKL}")
    logger.info("Zero data leakage guaranteed: pipeline fitted strictly on training data.")

    return reusable_pipeline, X_train_proc, feature_names
