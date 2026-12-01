"""
Supervised Classification Module.

Implements:
- K-Nearest Neighbors (KNN)
- Decision Tree Classifier
- Random Forest Classifier
- Support Vector Machine (SVC with probability calibration)
- Gaussian Naive Bayes
- Gradient Boosting Classifier

Every classifier is wrapped in a Scikit-learn Pipeline(preprocessor -> model)
so cross-validation and holdout evaluation are completely leak-free.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from modules.preprocessing import (
    PreprocessingConfig,
    extract_feature_names,
    prepare_single_sample,
    split_dataset,
)
from utils.helpers import safe_float, to_serializable
from utils.visualization import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_curves,
)


def build_classifier(algorithm: str, params: Optional[Dict[str, Any]] = None, random_state: int = 42) -> Any:
    """Instantiate a Scikit-learn classifier with validated hyperparameters."""
    p = params or {}
    algo = algorithm.lower()

    if algo == "knn":
        return KNeighborsClassifier(
            n_neighbors=max(1, int(p.get("n_neighbors", 5))),
            weights=p.get("weights", "uniform"),
            metric=p.get("metric", "minkowski"),
        )
    if algo == "decision_tree":
        max_depth = p.get("max_depth")
        max_depth = int(max_depth) if max_depth not in (None, "", 0, "None") else None
        return DecisionTreeClassifier(
            max_depth=max_depth,
            criterion=p.get("criterion", "gini"),
            min_samples_split=max(2, int(p.get("min_samples_split", 2))),
            random_state=random_state,
        )
    if algo == "random_forest":
        max_depth = p.get("max_depth")
        max_depth = int(max_depth) if max_depth not in (None, "", 0, "None") else None
        return RandomForestClassifier(
            n_estimators=max(10, int(p.get("n_estimators", 100))),
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )
    if algo == "svm":
        return SVC(
            C=float(p.get("C", 1.0)),
            kernel=p.get("kernel", "rbf"),
            gamma=p.get("gamma", "scale"),
            probability=True,
            random_state=random_state,
        )
    if algo == "naive_bayes":
        return GaussianNB(var_smoothing=float(p.get("var_smoothing", 1e-9)))
    if algo == "gradient_boosting":
        return GradientBoostingClassifier(
            n_estimators=max(10, int(p.get("n_estimators", 100))),
            learning_rate=float(p.get("learning_rate", 0.1)),
            max_depth=max(1, int(p.get("max_depth", 3))),
            random_state=random_state,
        )

    raise ValueError(f"Unsupported classification algorithm: '{algorithm}'")


def train_and_evaluate_classifier(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    algorithm: str,
    params: Optional[Dict[str, Any]] = None,
    prep_config: Optional[PreprocessingConfig] = None,
    cv_folds: int = 5,
) -> Dict[str, Any]:
    """Train a supervised classifier pipeline and return metrics, plots, and fitted model."""
    cfg = prep_config or PreprocessingConfig()
    split_data = split_dataset(df, feature_cols, target_col, task="classification", config=cfg)

    X_train = split_data["X_train"]
    X_test = split_data["X_test"]
    y_train = split_data["y_train"]
    y_test = split_data["y_test"]
    class_names = split_data["class_names"]

    # Adjust KNN n_neighbors safely if training set is small
    adj_params = dict(params or {})
    if algorithm.lower() == "knn":
        req_k = int(adj_params.get("n_neighbors", 5))
        max_k = max(1, len(X_train) - 1)
        adj_params["n_neighbors"] = min(req_k, max_k)

    estimator = build_classifier(algorithm, adj_params, random_state=cfg.random_state)
    pipeline = Pipeline([("preprocessor", split_data["preprocessor"]), ("model", estimator)])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    n_classes = len(class_names)
    avg_mode = "binary" if n_classes == 2 else "weighted"

    metrics: Dict[str, Any] = {
        "accuracy": safe_float(accuracy_score(y_test, y_pred)),
        "precision": safe_float(precision_score(y_test, y_pred, average=avg_mode, zero_division=0)),
        "recall": safe_float(recall_score(y_test, y_pred, average=avg_mode, zero_division=0)),
        "f1_score": safe_float(f1_score(y_test, y_pred, average=avg_mode, zero_division=0)),
        "train_accuracy": safe_float(accuracy_score(y_train, pipeline.predict(X_train))),
    }

    # Leak-free cross-validation on training split
    min_class_count = int(np.min(np.bincount(y_train)))
    effective_folds = min(max(2, cv_folds), min_class_count) if min_class_count >= 2 else 0
    if effective_folds >= 2:
        cv = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=cfg.random_state)
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")
        metrics["cv_mean_accuracy"] = safe_float(np.mean(cv_scores))
        metrics["cv_std_accuracy"] = safe_float(np.std(cv_scores))
        metrics["cv_folds_used"] = int(effective_folds)
    else:
        metrics["cv_mean_accuracy"] = None
        metrics["cv_std_accuracy"] = None
        metrics["cv_folds_used"] = 0

    # ROC-AUC and ROC curves
    roc_plot = None
    if hasattr(pipeline, "predict_proba"):
        y_proba = pipeline.predict_proba(X_test)
        try:
            if n_classes == 2:
                fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1])
                auc_val = float(roc_auc_score(y_test, y_proba[:, 1]))
                metrics["roc_auc"] = safe_float(auc_val)
                roc_plot = plot_roc_curves(
                    [{"label": f"Class {class_names[1]}", "fpr": fpr, "tpr": tpr, "auc": auc_val}],
                    title=f"{algorithm.upper()} ROC Curve",
                )
            else:
                y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))
                auc_val = float(roc_auc_score(y_test_bin, y_proba, multi_class="ovr", average="weighted"))
                metrics["roc_auc"] = safe_float(auc_val)
                curves = []
                for idx, cls_name in enumerate(class_names):
                    if np.sum(y_test_bin[:, idx]) > 0:
                        fpr, tpr, _ = roc_curve(y_test_bin[:, idx], y_proba[:, idx])
                        cls_auc = float(roc_auc_score(y_test_bin[:, idx], y_proba[:, idx]))
                        curves.append({"label": f"{cls_name}", "fpr": fpr, "tpr": tpr, "auc": cls_auc})
                if curves:
                    roc_plot = plot_roc_curves(curves, title=f"{algorithm.upper()} Multiclass ROC (OvR)")
        except Exception:
            metrics["roc_auc"] = None

    cm = confusion_matrix(y_test, y_pred, labels=list(range(n_classes)))
    cm_plot = plot_confusion_matrix(cm, class_names, title=f"{algorithm.upper()} Confusion Matrix")

    # Feature importance (tree-based or permutation importance fallback)
    fitted_prep = pipeline.named_steps["preprocessor"]
    fitted_model = pipeline.named_steps["model"]
    transformed_names = extract_feature_names(fitted_prep, feature_cols)

    if hasattr(fitted_model, "feature_importances_"):
        imp_values = fitted_model.feature_importances_
        imp_names = transformed_names
        imp_title = "Model Feature Importance"
    else:
        perm = permutation_importance(pipeline, X_test, y_test, n_repeats=5, random_state=cfg.random_state)
        imp_values = perm.importances_mean
        imp_names = feature_cols
        imp_title = "Permutation Feature Importance (Test Set)"

    importance_plot = plot_feature_importance(imp_names, imp_values, title=imp_title)

    cls_report = classification_report(
        y_test,
        y_pred,
        labels=list(range(n_classes)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "pipeline": pipeline,
        "feature_cols": feature_cols,
        "numeric_cols": split_data["numeric_cols"],
        "class_names": class_names,
        "metrics": metrics,
        "classification_report": to_serializable(cls_report),
        "train_rows": split_data["train_rows"],
        "test_rows": split_data["test_rows"],
        "plots": {
            "confusion_matrix": cm_plot,
            "roc_curve": roc_plot,
            "feature_importance": importance_plot,
        },
    }


def predict_single_classification(
    trained_bundle: Dict[str, Any],
    sample_dict: Dict[str, Any],
) -> Dict[str, Any]:
    """Run inference on a single user-supplied sample using the fitted pipeline."""
    pipeline: Pipeline = trained_bundle["pipeline"]
    sample_df = prepare_single_sample(
        sample_dict,
        trained_bundle["feature_cols"],
        trained_bundle["numeric_cols"],
    )
    pred_idx = int(pipeline.predict(sample_df)[0])
    class_names = trained_bundle["class_names"]
    pred_label = class_names[pred_idx]

    probabilities = {}
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(sample_df)[0]
        probabilities = {cls: safe_float(prob) for cls, prob in zip(class_names, probs)}

    return {
        "predicted_class": pred_label,
        "probabilities": probabilities,
    }
