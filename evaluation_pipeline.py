"""
Module 5 Week A — Integration: ML Evaluation Pipeline

Build a structured evaluation pipeline that compares 5 model
configurations using cross-validation with ColumnTransformer + Pipeline.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_validate, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, make_scorer

NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges",
                    "num_support_calls", "senior_citizen",
                    "has_partner", "has_dependents"]

CATEGORICAL_FEATURES = ["gender", "contract_type", "internet_service",
                        "payment_method"]


def load_and_prepare(filepath="data/telecom_churn.csv"):
    """Load data and separate features from target.

    Returns:
        Tuple of (X, y) where X is a DataFrame of features
        and y is a Series of the target (churned).
    """
    # TODO: Load CSV, drop customer_id, separate features and target
    df = pd.read_csv(filepath)
    df.drop(columns=["customer_id"], inplace=True)
    X = df.drop(columns=["churned"])
    y = df["churned"]
    return X, y


def build_preprocessor():
    """Build a ColumnTransformer for numeric and categorical features.

    Returns:
        ColumnTransformer that scales numeric features and
        one-hot encodes categorical features.
    """
    # TODO: Create a ColumnTransformer with StandardScaler for numeric
    #       and OneHotEncoder for categorical columns
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(), CATEGORICAL_FEATURES)
        ]
    )
    return preprocessor


def define_models():
    """Define the 5 model configurations to compare.

    Two dummy baselines are included to teach two different lessons:
    most_frequent demonstrates the accuracy inflation problem on imbalanced
    data; stratified shows what random guessing in proportion to class
    frequencies looks like, so F1 carries meaningful signal when comparing.

    Returns:
        Dictionary mapping model name to (preprocessor, model) Pipeline.
    """
    # TODO: Create 5 Pipelines, each using the preprocessor + a model:
    #   1. "LogReg_default" — LogisticRegression with default C
    #   2. "LogReg_L1" — LogisticRegression with C=0.1, penalty='l1', solver='saga'
    #   3. "RidgeClassifier" — RidgeClassifier
    #   4. "Dummy_most_frequent" — DummyClassifier(strategy='most_frequent')
    #   5. "Dummy_stratified" — DummyClassifier(strategy='stratified', random_state=42)
    models = {
        "LogReg_default": Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42))]),
        "LogReg_L1": Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", LogisticRegression(C=0.1, solver='saga', l1_ratio=1.0, class_weight="balanced", max_iter=2000, random_state=42))]),
        "RidgeClassifier": Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", RidgeClassifier(class_weight="balanced", random_state=42))]),
        "Dummy_most_frequent": Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", DummyClassifier(strategy='most_frequent'))]),
        "Dummy_stratified": Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", DummyClassifier(strategy='stratified', random_state=42))])
    }
    return models 


def evaluate_models(models, X, y, cv=5, random_state=42):
    """Run cross-validation on all models and return results.

    Args:
        models: Dictionary of {name: Pipeline}.
        X: Feature DataFrame.
        y: Target Series.
        cv: Number of folds.
        random_state: Random seed.

    Returns:
        DataFrame with columns: model, accuracy_mean, accuracy_std,
        precision_mean, recall_mean, f1_mean.
    """
    # TODO: Loop over models, run cross_validate with scoring metrics,
    #       collect results into a DataFrame
    
    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": "recall",
        "f1": "f1",
    }

    results = []
    for name, model in models.items():
        scores = cross_validate(
            model,
            X,
            y,
            cv=cv_splitter,
            scoring=scoring,
            return_train_score=True
        )
        results.append({
            'model': name,
            'accuracy_mean': scores['test_accuracy'].mean(),
            'accuracy_std': scores['test_accuracy'].std(),
            'precision_mean': scores['test_precision'].mean(),
            'precision_std': scores['test_precision'].std(),
            'recall_mean': scores['test_recall'].mean(),
            'recall_std': scores['test_recall'].std(),
            'f1_mean': scores['test_f1'].mean(),
            'f1_std': scores['test_f1'].std()
        })
    return pd.DataFrame(results)


def final_evaluation(pipeline, X_train, X_test, y_train, y_test):
    """Train a pipeline on full training data and evaluate on the held-out test set.

    Use this on the best model from Task 4 as a final sanity check — the
    test-set metrics should be close to the CV estimates if the model
    generalizes. If they diverge substantially, the CV estimates were
    optimistic and you should investigate.

    Args:
        pipeline: An unfitted sklearn Pipeline (one entry from define_models).
        X_train, X_test: Feature DataFrames (train and held-out test).
        y_train, y_test: Target Series (train and held-out test).

    Returns:
        Dictionary with keys: 'accuracy', 'precision', 'recall', 'f1'.
    """
    # TODO: Fit the pipeline on (X_train, y_train), predict on X_test,
    #       compute and return the 4 metrics as a dictionary
    
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    return {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred)
    }


def recommend_model(results_df):
    """Print a recommendation based on the results.

    Args:
        results_df: DataFrame from evaluate_models.
    """
    print("\n=== Model Comparison Table (CV results) ===")
    print(results_df.to_string(index=False))
    print("\n=== Recommendation ===")
    print("Write your recommendation in the PR description.")


if __name__ == "__main__":
    data = load_and_prepare()
    if data is not None:
        X, y = data
        print(f"Data: {X.shape[0]} rows, {X.shape[1]} features")
        print(f"Churn rate: {y.mean():.2%}")

        # Create 80/20 train/test split. The test set is held out for the
        # final evaluation in Task 5 — do not use it during cross-validation.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows")

        models = define_models()
        if models:
            # Task 4: cross-validation on training data only
            results = evaluate_models(models, X_train, y_train)
            if results is not None:
                recommend_model(results)

                # Task 5: final evaluation on the held-out test set.
                # TODO: Select the best model from the results DataFrame
                #       (e.g., highest f1_mean among non-dummy rows), look it
                #       up in the models dict, call final_evaluation with the
                #       split, and print the final test-set metrics. Compare
                #       them to the CV estimates.
                best_model = results[results['f1_mean'] == results['f1_mean'].max()]['model'].values[0]
                best_model = models[best_model]
                metrics = final_evaluation(best_model, X_train, X_test, y_train, y_test)
                print(metrics)
                print(f"Best model: {best_model}")
                print(f"Metrics: {metrics}")
                print(f"CV estimates: {results}")
                print(f"Test set metrics: {metrics}")
                print(f"Test set metrics: {metrics}")


"""
Task 6 Recommendation:
I recommend `RidgeClassifier` because it achieved the best cross-validated F1 score among the real models (F1=0.3406) and improved to F1=0.3810 on the held-out test set, indicating the selection is stable rather than a CV artifact.
Accuracy alone is not sufficient for churn detection because missed churners are costlier than false alarms; the `Dummy_most_frequent` baseline reached high accuracy (0.8375) while delivering zero recall and F1=0.0000, which makes it operationally useless.
The recommended model shows the intended precision-recall trade-off for this problem: lower precision (0.2689 test) but much higher recall (0.6531 test), meaning it captures most likely churners at the expense of more false positives.
Comparing against both dummies clarifies performance: it strongly beats the most-frequent dummy (F1 +0.3406 in CV) and also beats the stratified random baseline (F1 +0.1676 in CV, 0.3406 vs 0.1730), so it is learning real signal beyond class-frequency guessing.
This margin is meaningful but still modest, so I would treat this linear model as a solid baseline for retention triage rather than a final production model, and validate whether Week B tree-based methods can improve F1/recall without making precision unacceptable.
"""