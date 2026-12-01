"""
Model Comparison & Evaluation Benchmark Module.

Trains multiple classifiers or regressors on the exact same leak-free
train/test split and cross-validation folds so students can compare
bias-variance behavior, runtime, and generalization side-by-side.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from modules.preprocessing import PreprocessingConfig, split_dataset
from modules.regression import build_regressor
from modules.supervised import build_classifier
from utils.helpers import safe_float, to_serializable
from utils.visualization import plot_model_comparison


def compare_models(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    task: str,
    selected_models: Optional[List[str]] = None,
    prep_config: Optional[PreprocessingConfig] = None,
    cv_folds: int = 5,
) -> Dict[str, Any]:
    """Benchmark multiple models on identical splits & CV folds."""
    cfg = prep_config or PreprocessingConfig()
    split_data = split_dataset(df, feature_cols, target_col, task=task, config=cfg)

    X_train = split_data["X_train"]
    X_test = split_data["X_test"]
    y_train = split_data["y_train"]
    y_test = split_data["y_test"]

    results: List[Dict[str, Any]] = []

    if task == "classification":
        default_algos = [
            ("Logistic Regression", "logistic_regression"),
            ("K-Nearest Neighbors", "knn"),
            ("Decision Tree", "decision_tree"),
            ("Random Forest", "random_forest"),
            ("SVM (RBF)", "svm"),
            ("Gaussian Naive Bayes", "naive_bayes"),
            ("Gradient Boosting", "gradient_boosting"),
        ]
        n_classes = len(split_data["class_names"])
        avg_mode = "binary" if n_classes == 2 else "weighted"
        min_cls = int(np.min(np.bincount(y_train)))
        folds = min(max(2, cv_folds), min_cls) if min_cls >= 2 else 0
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=cfg.random_state) if folds >= 2 else None

        for label, key in default_algos:
            if selected_models and key not in selected_models:
                continue
            t0 = time.perf_counter()
            if key == "logistic_regression":
                est = LogisticRegression(max_iter=1000, random_state=cfg.random_state)
            elif key == "knn":
                est = build_classifier(key, {"n_neighbors": min(5, max(1, len(X_train) - 1))}, cfg.random_state)
            else:
                est = build_classifier(key, {}, cfg.random_state)

            pipe = Pipeline([("preprocessor", split_data["preprocessor"]), ("model", est)])
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            cv_acc = None
            if cv is not None:
                cv_acc = safe_float(np.mean(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")))

            roc_auc = None
            if hasattr(pipe, "predict_proba"):
                try:
                    proba = pipe.predict_proba(X_test)
                    if n_classes == 2:
                        roc_auc = safe_float(roc_auc_score(y_test, proba[:, 1]))
                    else:
                        roc_auc = safe_float(roc_auc_score(y_test, proba, multi_class="ovr", average="weighted"))
                except Exception:
                    roc_auc = None

            results.append(
                {
                    "model": label,
                    "key": key,
                    "accuracy": safe_float(accuracy_score(y_test, y_pred)),
                    "precision": safe_float(precision_score(y_test, y_pred, average=avg_mode, zero_division=0)),
                    "recall": safe_float(recall_score(y_test, y_pred, average=avg_mode, zero_division=0)),
                    "f1_score": safe_float(f1_score(y_test, y_pred, average=avg_mode, zero_division=0)),
                    "roc_auc": roc_auc,
                    "cv_accuracy": cv_acc,
                    "fit_time_ms": round(elapsed_ms, 1),
                }
            )

        results.sort(key=lambda r: (r["f1_score"] or 0.0, r["accuracy"] or 0.0), reverse=True)
        chart = plot_model_comparison(
            [r["model"] for r in results],
            [r["f1_score"] or 0.0 for r in results],
            metric_label="F1 Score (Higher is Better)",
            title="Classifier Comparison (F1 Score)",
        )
        best_model = results[0]["model"] if results else None

    elif task == "regression":
        default_algos = [
            ("Linear Regression", "linear"),
            ("Ridge Regression", "ridge"),
            ("Lasso Regression", "lasso"),
            ("Polynomial (deg=2)", "polynomial"),
            ("Decision Tree", "decision_tree"),
            ("Random Forest", "random_forest"),
            ("SVR (RBF)", "svr"),
        ]
        folds = min(max(2, cv_folds), len(X_train))
        cv = KFold(n_splits=folds, shuffle=True, random_state=cfg.random_state) if folds >= 2 else None

        for label, key in default_algos:
            if selected_models and key not in selected_models:
                continue
            t0 = time.perf_counter()
            est = build_regressor(key, {}, cfg.random_state)
            pipe = Pipeline([("preprocessor", split_data["preprocessor"]), ("model", est)])
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            mse = float(mean_squared_error(y_test, y_pred))
            cv_r2 = safe_float(np.mean(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2"))) if cv else None

            results.append(
                {
                    "model": label,
                    "key": key,
                    "r2": safe_float(r2_score(y_test, y_pred)),
                    "rmse": safe_float(np.sqrt(mse)),
                    "mae": safe_float(mean_absolute_error(y_test, y_pred)),
                    "mse": safe_float(mse),
                    "cv_r2": cv_r2,
                    "fit_time_ms": round(elapsed_ms, 1),
                }
            )

        results.sort(key=lambda r: r["r2"] if r["r2"] is not None else -999.0, reverse=True)
        chart = plot_model_comparison(
            [r["model"] for r in results],
            [r["r2"] if r["r2"] is not None else 0.0 for r in results],
            metric_label="R² Score (Higher is Better)",
            title="Regressor Comparison (R² Score)",
        )
        best_model = results[0]["model"] if results else None
    else:
        raise ValueError("Model comparison supports 'classification' or 'regression' tasks.")

    return {
        "task": task,
        "train_rows": split_data["train_rows"],
        "test_rows": split_data["test_rows"],
        "best_model": best_model,
        "results": to_serializable(results),
        "comparison_plot": chart,
    }
