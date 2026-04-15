Challenge Extensions

These are optional extensions for learners who want to go deeper. They are not graded and do not affect your integration score. No starter code is provided – design and implement these independently.
Tier 1: Per-Class Analysis

The default cross_validate with scoring="precision" computes precision for the positive class only. Extend your pipeline to compute per-class metrics:

    Run cross_val_predict to get out-of-fold predictions for the full training set.
    Generate a full classification_report from the aggregated out-of-fold predictions for each model.
    Identify which model performs best specifically on the minority class (churned customers) and whether this changes your recommendation.
    Discuss what happens to per-class recall when you switch from the default LogisticRegression to the L1-regularized version.

Tier 2: Pipeline Factory with Feature Engineering

Refactor your evaluation pipeline into a reusable module:

    Write a build_pipeline(model, numeric_features, categorical_features) factory function that constructs a ColumnTransformer + model pipeline from arguments.
    Add a feature engineering step inside the pipeline: create interaction features (e.g., tenure * monthly_charges) and polynomial features for the numeric columns using PolynomialFeatures(degree=2, interaction_only=True).
    Re-run the model comparison with and without feature engineering.
    Document the results: does feature engineering improve any model? Does it hurt any model? Connect your findings to the bias-variance tradeoff.

Tier 3: Custom Cross-Validation Engine

Implement stratified k-fold cross-validation from scratch using only NumPy and pandas (no cross_val_score, no StratifiedKFold):

    Write a function that takes X, y, a model, and k, and returns an array of k scores.
    Your fold assignment must preserve class proportions (implement the stratification logic yourself).
    Handle edge cases: what if k does not divide evenly into the data? What if one class has fewer than k members?
    Validate your implementation by comparing its output to scikit-learn’s cross_val_score on the same data with the same random_state.
    Write at least 3 pytest tests for your implementation covering: correct number of folds, non-overlapping test sets across folds, and preserved class ratios within each fold.


