"""
Stage 2: Split
==============
Key Task: Stratified train/test split; keep the test set untouched
Output:   Fixed split with random seed
Component: Data handling

Cardinal Rule:
"Stages 1 to 6 use only the training data or create/download data accordingly.
 The test set is used once, at Stage 7."
"""

import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_DIR, TRAIN_DATA_PATH, TEST_DATA_PATH,
    STAGE2_SPLIT_META, TEST_SIZE, RANDOM_STATE
)
from src.logging_config import get_logger

logger = get_logger('stage2_split')


def run_stage2_split(df: pd.DataFrame, test_size: float = None, random_state: int = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Executes Stage 2: Fixed Stratified Train/Test Split.
    - Performs stratified split preserving target class ratio.
    - Persists train and test sets into data/ directory.
    - Saves split metadata (random seed, sample counts, class distributions).
    - CRITICAL: X_test and y_test are quarantined and held completely untouched until Stage 7.
    """
    test_size = test_size or TEST_SIZE
    random_state = random_state or RANDOM_STATE

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(STAGE2_SPLIT_META), exist_ok=True)

    logger.info("Executing Stage 2: Stratified Train/Test Split...")
    logger.info(f"Parameters: test_size={test_size}, random_state={random_state}, stratify=Class")

    X = df.drop(columns=['Class'])
    y = df['Class']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)

    train_df.to_csv(TRAIN_DATA_PATH, index=False)
    test_df.to_csv(TEST_DATA_PATH, index=False)

    metadata = {
        'stage': 'Stage 2: Split',
        'random_state': random_state,
        'test_size': test_size,
        'train_samples': int(len(train_df)),
        'test_samples': int(len(test_df)),
        'train_genuine': int((y_train == 0).sum()),
        'train_fraud': int((y_train == 1).sum()),
        'train_fraud_rate': float((y_train == 1).mean()),
        'test_genuine': int((y_test == 0).sum()),
        'test_fraud': int((y_test == 1).sum()),
        'test_fraud_rate': float((y_test == 1).mean()),
        'quarantined_test_path': TEST_DATA_PATH,
        'rule_enforced': 'Stages 1-6 use training split ONLY. Test split untouched until Stage 7.'
    }

    with open(STAGE2_SPLIT_META, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=4)

    logger.info(f"Fixed split completed successfully with random seed {random_state}:")
    logger.info(f"  Training Set: {len(train_df):,} samples ({metadata['train_fraud']} frauds = {metadata['train_fraud_rate']*100:.3f}%)")
    logger.info(f"  Test Set:     {len(test_df):,} samples ({metadata['test_fraud']} frauds = {metadata['test_fraud_rate']*100:.3f}%)")
    logger.info(f"  Split metadata saved to {STAGE2_SPLIT_META}")
    logger.info("  [CARDINAL RULE ENFORCED] Test partition saved and strictly quarantined until Stage 7.")

    return X_train, X_test, y_train, y_test
