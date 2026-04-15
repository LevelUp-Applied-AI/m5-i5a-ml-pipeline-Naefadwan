"""Tests for optional challenge custom CV engine and helpers."""

import os
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from challange.challenges import custom_stratified_kfold_scores, make_stratified_folds
from evaluation_pipeline import load_and_prepare

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "telecom_churn.csv"
)


def test_make_stratified_folds_returns_correct_number_of_folds():
    """Custom fold maker should return exactly k test folds."""
    _, y = load_and_prepare(DATA_PATH)
    k = 5
    folds = make_stratified_folds(y, k=k, random_state=42)
    assert len(folds) == k
    assert all(len(fold) > 0 for fold in folds)


def test_make_stratified_folds_has_non_overlapping_test_sets():
    """Test indices should not overlap across folds."""
    _, y = load_and_prepare(DATA_PATH)
    folds = make_stratified_folds(y, k=5, random_state=42)
    concatenated = np.concatenate(folds)
    assert len(concatenated) == len(np.unique(concatenated))
    assert len(concatenated) == len(y)


def test_make_stratified_folds_preserves_class_ratios():
    """Each fold's positive rate should be close to global positive rate."""
    _, y = load_and_prepare(DATA_PATH)
    global_ratio = float(np.mean(y))
    folds = make_stratified_folds(y, k=5, random_state=42)

    for test_idx in folds:
        fold_ratio = float(np.mean(np.asarray(y)[test_idx]))
        assert abs(fold_ratio - global_ratio) < 0.03


def test_custom_scores_roughly_match_sklearn_cross_val_score():
    """Custom CV implementation should be numerically close to sklearn's."""
    X, y = load_and_prepare(DATA_PATH)
    X_small = pd.get_dummies(X, drop_first=False)
    model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)

    custom_scores = custom_stratified_kfold_scores(
        X_small, y, model=model, k=5, scorer=f1_score, random_state=42
    )
    sklearn_scores = cross_val_score(
        model,
        X_small,
        y,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="f1",
    )

    assert len(custom_scores) == 5
    assert np.isfinite(custom_scores).all()
    assert abs(custom_scores.mean() - sklearn_scores.mean()) < 0.05


def test_make_stratified_folds_raises_when_class_count_less_than_k():
    """Edge case: if a class has fewer than k members, raise ValueError."""
    y = np.array([0, 0, 0, 1])
    with pytest.raises(ValueError):
        make_stratified_folds(y, k=3, random_state=42)
