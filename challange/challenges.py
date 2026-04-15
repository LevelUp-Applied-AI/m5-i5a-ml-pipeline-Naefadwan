"""Optional challenge implementations for Integration 5A.

This module contains:
1) Per-class analysis using out-of-fold predictions.
2) A reusable pipeline factory with optional feature engineering.
3) A custom stratified k-fold engine implemented with NumPy/pandas only.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import sys
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler


@dataclass(frozen=True)
class PerClassResult:
    """Container for per-class challenge output."""

    summary_table: pd.DataFrame
    best_model_for_minority_recall: str


def build_pipeline(
    model,
    numeric_features: list[str],
    categorical_features: list[str],
    use_feature_engineering: bool = False,
) -> Pipeline:
    """Build ColumnTransformer + estimator pipeline from arguments.

    When ``use_feature_engineering`` is True, numeric columns are expanded with
    polynomial interaction-only features (degree 2), which includes terms such
    as tenure * monthly_charges.
    """
    if use_feature_engineering:
        numeric_transformer = Pipeline(
            steps=[
                (
                    "poly",
                    PolynomialFeatures(
                        degree=2, interaction_only=True, include_bias=False
                    ),
                ),
                ("scaler", StandardScaler()),
            ]
        )
    else:
        numeric_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def compare_feature_engineering(
    model_dict: dict[str, object],
    X: pd.DataFrame,
    y: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
    cv: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare CV performance with and without feature engineering."""
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    rows: list[dict[str, float | str]] = []

    for model_name, estimator in model_dict.items():
        for use_fe in (False, True):
            pipeline = build_pipeline(
                model=clone(estimator),
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                use_feature_engineering=use_fe,
            )
            scores = cross_validate(
                pipeline,
                X,
                y,
                cv=splitter,
                scoring=["accuracy", "precision", "recall", "f1"],
            )
            rows.append(
                {
                    "model": model_name,
                    "feature_engineering": "with_fe" if use_fe else "without_fe",
                    "accuracy_mean": float(scores["test_accuracy"].mean()),
                    "precision_mean": float(scores["test_precision"].mean()),
                    "recall_mean": float(scores["test_recall"].mean()),
                    "f1_mean": float(scores["test_f1"].mean()),
                }
            )
    return pd.DataFrame(rows)


def analyze_per_class_metrics(
    models: dict[str, Pipeline],
    X: pd.DataFrame,
    y: pd.Series,
    cv: int = 5,
    random_state: int = 42,
) -> PerClassResult:
    """Run out-of-fold prediction analysis and return per-class report summary."""
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    rows: list[dict[str, float | str]] = []

    for name, pipeline in models.items():
        y_pred = cross_val_predict(pipeline, X, y, cv=splitter)
        report = classification_report(y, y_pred, output_dict=True, zero_division=0)
        rows.append(
            {
                "model": name,
                "class_0_precision": report["0"]["precision"],
                "class_0_recall": report["0"]["recall"],
                "class_1_precision": report["1"]["precision"],
                "class_1_recall": report["1"]["recall"],
                "class_1_f1": report["1"]["f1-score"],
            }
        )

    summary = pd.DataFrame(rows).sort_values("class_1_recall", ascending=False)
    best_model = str(summary.iloc[0]["model"])
    return PerClassResult(
        summary_table=summary.reset_index(drop=True),
        best_model_for_minority_recall=best_model,
    )


def _safe_index(X, indices: np.ndarray):
    """Index pandas DataFrame/Series or NumPy arrays with integer indices."""
    if isinstance(X, (pd.DataFrame, pd.Series)):
        return X.iloc[indices]
    return X[indices]


def make_stratified_folds(
    y: pd.Series | np.ndarray,
    k: int,
    random_state: int = 42,
) -> list[np.ndarray]:
    """Create stratified test folds from scratch using only NumPy/pandas logic."""
    y_array = np.asarray(y)
    n_samples = len(y_array)
    if k <= 1:
        raise ValueError("k must be greater than 1.")
    if k > n_samples:
        raise ValueError("k cannot be greater than the number of samples.")

    rng = np.random.default_rng(random_state)
    unique_classes = np.unique(y_array)
    class_indices: dict[int | float | str, np.ndarray] = {}

    for class_value in unique_classes:
        idx = np.where(y_array == class_value)[0]
        if len(idx) < k:
            raise ValueError(
                f"Class {class_value} has {len(idx)} samples, fewer than k={k}."
            )
        class_indices[class_value] = rng.permutation(idx)

    folds: list[list[int]] = [[] for _ in range(k)]
    for class_value in unique_classes:
        for i, sample_idx in enumerate(class_indices[class_value]):
            folds[i % k].append(int(sample_idx))

    fold_arrays = [np.array(sorted(fold), dtype=int) for fold in folds]
    all_indices = np.concatenate(fold_arrays)
    if len(np.unique(all_indices)) != n_samples:
        raise ValueError("Fold construction failed: overlapping or missing indices.")
    return fold_arrays


def custom_stratified_kfold_scores(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    model,
    k: int = 5,
    scorer: Callable[[np.ndarray, np.ndarray], float] = f1_score,
    random_state: int = 42,
) -> np.ndarray:
    """Evaluate a model using custom stratified folds and return k scores."""
    y_array = np.asarray(y)
    folds = make_stratified_folds(y_array, k=k, random_state=random_state)
    all_indices = np.arange(len(y_array))
    scores: list[float] = []

    for test_idx in folds:
        train_idx = np.setdiff1d(all_indices, test_idx, assume_unique=True)
        X_train = _safe_index(X, train_idx)
        y_train = _safe_index(y, train_idx)
        X_test = _safe_index(X, test_idx)
        y_test = _safe_index(y, test_idx)

        fitted = clone(model)
        fitted.fit(X_train, y_train)
        y_pred = fitted.predict(X_test)
        scores.append(float(scorer(y_test, y_pred)))

    return np.array(scores, dtype=float)


def _run_demo() -> None:
    """Run all challenge tasks and print concise outputs."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from sklearn.linear_model import LogisticRegression, RidgeClassifier

    from evaluation_pipeline import (
        CATEGORICAL_FEATURES,
        NUMERIC_FEATURES,
        define_models,
        load_and_prepare,
    )

    data_path = os.path.join(repo_root, "data", "telecom_churn.csv")
    X, y = load_and_prepare(data_path)

    print("=== Challenge 1: Per-class analysis ===")
    per_class = analyze_per_class_metrics(define_models(), X, y)
    print(per_class.summary_table.to_string(index=False))
    print(
        "\nBest model for minority-class recall:",
        per_class.best_model_for_minority_recall,
    )

    print("\n=== Challenge 2: Feature engineering comparison ===")
    estimators = {
        "LogReg": LogisticRegression(
            max_iter=2000,
            solver="liblinear",
            class_weight="balanced",
            random_state=42,
        ),
        "Ridge": RidgeClassifier(class_weight="balanced", random_state=42),
    }
    fe_results = compare_feature_engineering(
        model_dict=estimators,
        X=X,
        y=y,
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        cv=5,
        random_state=42,
    )
    print(fe_results.to_string(index=False))

    print("\n=== Challenge 3: Custom stratified CV scores ===")
    X_dense = pd.get_dummies(X, drop_first=False)
    custom_scores = custom_stratified_kfold_scores(
        X=X_dense,
        y=y,
        model=LogisticRegression(
            max_iter=2000,
            solver="liblinear",
            class_weight="balanced",
            random_state=42,
        ),
        k=5,
        scorer=f1_score,
        random_state=42,
    )
    print("Fold F1 scores:", np.array2string(custom_scores, precision=4))
    print("Mean F1:", float(custom_scores.mean()))


if __name__ == "__main__":
    _run_demo()
