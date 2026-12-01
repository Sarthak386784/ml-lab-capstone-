"""
Regression Module.

Implements:
- Linear Regression (OLS)
- Ridge Regression (L2 Regularization)
- Lasso Regression (L1 Regularization)
- Polynomial Regression (Pipeline with PolynomialFeatures + Ridge/Linear)
- Decision Tree Regressor
- Random Forest Regressor
- Support Vector Regressor (SVR)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from modules.preprocessing import (
    PreprocessingConfig,
    extract_feature_names,
    prepare_single_sample,
    split_dataset,
)
from utils.helpers import safe_float
from utils.visualization import (
    plot_actual_vs_predicted,
    plot_feature_importance,
    plot_residuals,
)


def build_regressor(algorithm: str, params: Optional[Dict[str, Any]] = None, random_state: int = 42) -> Any:
    """Instantiate a Scikit-learn regressor (or polynomial pipeline) with validated hyperparameters."""
    p = params or {}
    algo = algorithm.lower()

    if algo == "linear":
        return LinearRegression()
    if algo == "ridge":
        return Ridge(alpha=float(p.get("alpha", 1.0)), random_state=random_state)
    if algo == "lasso":
        return Lasso(alpha=float(p.get("alpha", 0.1)), max_iter=5000, random_state=random_state)
    if algo == "polynomial":
        degree = min(4, max(2, int(p.get("degree", 2))))
        alpha = float(p.get("alpha", 1.0))
        return Pipeline([
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("ridge", Ridge(alpha=alpha, random_state=random_state)),
        ])
    if algo == "decision_tree":
        max_depth = p.get("max_depth")
        max_depth = int(max_depth) if max_depth not in (None, "", 0, "None") else None
        return DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_split=max(2, int(p.get("min_samples_split", 2))),
            random_state=random_state,
        )
    if algo == "random_forest":
        max_depth = p.get("max_depth")
        max_depth = int(max_depth) if max_depth not in (None, "", 0, "None") else None
        return RandomForestRegressor(
            n_estimators=max(10, int(p.get("n_estimators", 100))),
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )
    if algo == "svr":
        return SVR(
            C=float(p.get("C", 1.0)),
            kernel=p.get("kernel", "rbf"),
            epsilon=float(p.get("epsilon", 0.1)),
        )

    raise ValueError(f"Unsupported regression algorithm: '{algorithm}'")


def train_and_evaluate_regressor(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    algorithm: str,
    params: Optional[Dict[str, Any]] = None,
    prep_config: Optional[PreprocessingConfig] = None,
    cv_folds: int = 5,
) -> Dict[str, Any]:
    """Train a regression pipeline and compute evaluation metrics and diagnostic plots."""
    cfg = prep_config or PreprocessingConfig()
    split_data = split_dataset(df, feature_cols, target_col, task="regression", config=cfg)

    X_train = split_data["X_train"]
    X_test = split_data["X_test"]
    y_train = split_data["y_train"]
    y_test = split_data["y_test"]

    estimator = build_regressor(algorithm, params, random_state=cfg.random_state)
    pipeline = Pipeline([("preprocessor", split_data["preprocessor"]), ("model", estimator)])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_train_pred = pipeline.predict(X_train)

    mse = float(mean_squared_error(y_test, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))

    n = len(y_test)
    p_count = X_test.shape[1]
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - p_count - 1) if n > p_count + 1 else None

    effective_folds = min(max(2, cv_folds), len(X_train))
    cv_r2_mean = None
    cv_r2_std = None
    if effective_folds >= 2:
        cv = KFold(n_splits=effective_folds, shuffle=True, random_state=cfg.random_state)
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="r2")
        cv_r2_mean = safe_float(np.mean(cv_scores))
        cv_r2_std = safe_float(np.std(cv_scores))

    metrics = {
        "mse": safe_float(mse),
        "rmse": safe_float(rmse),
        "mae": safe_float(mae),
        "r2": safe_float(r2),
        "adjusted_r2": safe_float(adj_r2) if adj_r2 is not None else None,
        "train_r2": safe_float(r2_score(y_train, y_train_pred)),
        "cv_mean_r2": cv_r2_mean,
        "cv_std_r2": cv_r2_std,
        "cv_folds_used": int(effective_folds),
    }

    actual_vs_pred_plot = plot_actual_vs_predicted(y_test, y_pred, title=f"{algorithm.title()} — Actual vs. Predicted")
    residuals_plot = plot_residuals(y_pred, y_test - y_pred, title=f"{algorithm.title()} — Residual Plot")

    fitted_prep = pipeline.named_steps["preprocessor"]
    fitted_model = pipeline.named_steps["model"]
    transformed_names = extract_feature_names(fitted_prep, feature_cols)

    coefficients = None
    if hasattr(fitted_model, "coef_"):
        imp_values = fitted_model.coef_
        imp_names = transformed_names
        imp_title = "Model Coefficients (Standardized Scale)"
        imp_xlabel = "Coefficient Value"
        coefficients = {name: safe_float(val) for name, val in zip(imp_names, imp_values)}
    elif hasattr(fitted_model, "feature_importances_"):
        imp_values = fitted_model.feature_importances_
        imp_names = transformed_names
        imp_title = "Tree Feature Importance"
        imp_xlabel = "Importance"
    else:
        perm = permutation_importance(pipeline, X_test, y_test, n_repeats=5, random_state=cfg.random_state)
        imp_values = perm.importances_mean
        imp_names = feature_cols
        imp_title = "Permutation Feature Importance (Test Set)"
        imp_xlabel = "Mean R² Decrease"

    importance_plot = plot_feature_importance(imp_names, imp_values, title=imp_title, xlabel=imp_xlabel)

    return {
        "pipeline": pipeline,
        "feature_cols": feature_cols,
        "numeric_cols": split_data["numeric_cols"],
        "target_col": target_col,
        "metrics": metrics,
        "coefficients": coefficients,
        "train_rows": split_data["train_rows"],
        "test_rows": split_data["test_rows"],
        "plots": {
            "actual_vs_predicted": actual_vs_pred_plot,
            "residuals": residuals_plot,
            "feature_importance": importance_plot,
        },
    }


def predict_single_regression(
    trained_bundle: Dict[str, Any],
    sample_dict: Dict[str, Any],
) -> Dict[str, Any]:
    """Predict continuous target value for a single user-provided sample."""
    pipeline: Pipeline = trained_bundle["pipeline"]
    sample_df = prepare_single_sample(
        sample_dict,
        trained_bundle["feature_cols"],
        trained_bundle["numeric_cols"],
    )
    pred_val = float(pipeline.predict(sample_df)[0])
    return {
        "predicted_value": safe_float(pred_val, digits=4),
        "target_col": trained_bundle["target_col"],
    }
