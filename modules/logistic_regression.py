"""
Dedicated Logistic Regression Lab Module.

Supports binary & multiclass Logistic Regression with:
- Tunable regularization C, penalty (l2 / l1), and solver
- Decision threshold tuning (for binary classification)
- Log-loss, ROC-AUC, Precision-Recall curve, Sigmoid logit visualization
- Odds ratios (exp(coef)) for feature interpretability
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize

from modules.preprocessing import (
    PreprocessingConfig,
    extract_feature_names,
    prepare_single_sample,
    split_dataset,
)
from utils.helpers import safe_float
from utils.visualization import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_precision_recall_curve,
    plot_roc_curves,
    plot_sigmoid_decision_curve,
)


def train_logistic_regression(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    params: Optional[Dict[str, Any]] = None,
    prep_config: Optional[PreprocessingConfig] = None,
) -> Dict[str, Any]:
    """Train Logistic Regression and produce interpretability, probability, and threshold diagnostics."""
    p = params or {}
    cfg = prep_config or PreprocessingConfig()
    split_data = split_dataset(df, feature_cols, target_col, task="classification", config=cfg)

    X_train = split_data["X_train"]
    X_test = split_data["X_test"]
    y_train = split_data["y_train"]
    y_test = split_data["y_test"]
    class_names = split_data["class_names"]
    n_classes = len(class_names)

    C_val = float(p.get("C", 1.0))
    penalty = p.get("penalty", "l2")
    max_iter = max(100, int(p.get("max_iter", 1000)))
    threshold = min(0.95, max(0.05, float(p.get("threshold", 0.5))))
    solver = "liblinear" if penalty == "l1" else "lbfgs"

    estimator = LogisticRegression(
        C=C_val,
        penalty=penalty,
        solver=solver,
        max_iter=max_iter,
        random_state=cfg.random_state,
    )
    pipeline = Pipeline([("preprocessor", split_data["preprocessor"]), ("model", estimator)])
    pipeline.fit(X_train, y_train)

    y_proba = pipeline.predict_proba(X_test)
    if n_classes == 2:
        y_pred = (y_proba[:, 1] >= threshold).astype(int)
    else:
        y_pred = np.argmax(y_proba, axis=1)

    avg_mode = "binary" if n_classes == 2 else "weighted"
    metrics: Dict[str, Any] = {
        "accuracy": safe_float(accuracy_score(y_test, y_pred)),
        "precision": safe_float(precision_score(y_test, y_pred, average=avg_mode, zero_division=0)),
        "recall": safe_float(recall_score(y_test, y_pred, average=avg_mode, zero_division=0)),
        "f1_score": safe_float(f1_score(y_test, y_pred, average=avg_mode, zero_division=0)),
        "log_loss": safe_float(log_loss(y_test, y_proba, labels=list(range(n_classes)))),
        "threshold": threshold if n_classes == 2 else None,
        "is_binary": n_classes == 2,
    }

    roc_plot = None
    pr_plot = None
    sigmoid_plot = None

    if n_classes == 2:
        fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1])
        auc_val = float(roc_auc_score(y_test, y_proba[:, 1]))
        metrics["roc_auc"] = safe_float(auc_val)
        roc_plot = plot_roc_curves(
            [{"label": f"Positive: {class_names[1]}", "fpr": fpr, "tpr": tpr, "auc": auc_val}],
            title="Logistic Regression ROC Curve",
        )

        prec_arr, rec_arr, _ = precision_recall_curve(y_test, y_proba[:, 1])
        ap = float(average_precision_score(y_test, y_proba[:, 1]))
        metrics["average_precision"] = safe_float(ap)
        pr_plot = plot_precision_recall_curve(prec_arr, rec_arr, ap)

        z_vals = pipeline.decision_function(X_test)
        sigmoid_plot = plot_sigmoid_decision_curve(z_vals, y_proba[:, 1], y_test, threshold=threshold)
    else:
        y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))
        auc_val = float(roc_auc_score(y_test_bin, y_proba, multi_class="ovr", average="weighted"))
        metrics["roc_auc"] = safe_float(auc_val)
        curves = []
        for idx, cls_name in enumerate(class_names):
            if np.sum(y_test_bin[:, idx]) > 0:
                fpr, tpr, _ = roc_curve(y_test_bin[:, idx], y_proba[:, idx])
                cls_auc = float(roc_auc_score(y_test_bin[:, idx], y_proba[:, idx]))
                curves.append({"label": cls_name, "fpr": fpr, "tpr": tpr, "auc": cls_auc})
        if curves:
            roc_plot = plot_roc_curves(curves, title="Multiclass Logistic Regression ROC (OvR)")

    cm = confusion_matrix(y_test, y_pred, labels=list(range(n_classes)))
    cm_plot = plot_confusion_matrix(
        cm,
        class_names,
        title=f"Confusion Matrix (Threshold={threshold:.2f})" if n_classes == 2 else "Confusion Matrix",
    )

    fitted_prep = pipeline.named_steps["preprocessor"]
    fitted_lr = pipeline.named_steps["model"]
    feat_names = extract_feature_names(fitted_prep, feature_cols)

    # Coefficients & Odds Ratios
    coef_arr = fitted_lr.coef_[0] if n_classes == 2 else np.mean(np.abs(fitted_lr.coef_), axis=0)
    coef_plot = plot_feature_importance(
        feat_names,
        coef_arr,
        title="Logistic Regression Log-Odds Coefficients" if n_classes == 2 else "Mean |Coefficient| Across Classes",
        xlabel="Coefficient (Log-Odds)" if n_classes == 2 else "Mean |Coef|",
    )

    odds_table = []
    if n_classes == 2:
        for fname, w in sorted(zip(feat_names, coef_arr), key=lambda x: abs(x[1]), reverse=True):
            odds_table.append(
                {
                    "feature": fname,
                    "coefficient": safe_float(w),
                    "odds_ratio": safe_float(np.exp(np.clip(w, -20, 20))),
                }
            )

    return {
        "pipeline": pipeline,
        "feature_cols": feature_cols,
        "numeric_cols": split_data["numeric_cols"],
        "class_names": class_names,
        "y_test": y_test,
        "y_proba": y_proba,
        "z_vals": pipeline.decision_function(X_test) if n_classes == 2 else None,
        "metrics": metrics,
        "odds_table": odds_table,
        "train_rows": split_data["train_rows"],
        "test_rows": split_data["test_rows"],
        "plots": {
            "confusion_matrix": cm_plot,
            "roc_curve": roc_plot,
            "precision_recall": pr_plot,
            "sigmoid_curve": sigmoid_plot,
            "coefficients": coef_plot,
        },
    }


def evaluate_threshold_shift(bundle: Dict[str, Any], threshold: float) -> Dict[str, Any]:
    """Recompute binary confusion matrix, metrics, and sigmoid plot for a new probability threshold."""
    class_names = bundle["class_names"]
    if len(class_names) != 2:
        raise ValueError("Decision threshold tuning applies to binary classification targets.")

    threshold = min(0.95, max(0.05, float(threshold)))
    y_test = bundle["y_test"]
    y_proba = bundle["y_proba"]
    y_pred = (y_proba[:, 1] >= threshold).astype(int)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    metrics = {
        "threshold": round(threshold, 2),
        "accuracy": safe_float(accuracy_score(y_test, y_pred)),
        "precision": safe_float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": safe_float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": safe_float(f1_score(y_test, y_pred, zero_division=0)),
    }
    return {
        "metrics": metrics,
        "confusion_matrix_plot": plot_confusion_matrix(
            cm, class_names, title=f"Confusion Matrix (Threshold={threshold:.2f})"
        ),
        "sigmoid_plot": plot_sigmoid_decision_curve(
            bundle["z_vals"], y_proba[:, 1], y_test, threshold=threshold
        ),
    }


def predict_single_logistic(bundle: Dict[str, Any], sample_dict: Dict[str, Any], threshold: float = 0.5) -> Dict[str, Any]:
    """Predict class label and exact class probabilities for one sample."""
    pipeline: Pipeline = bundle["pipeline"]
    sample_df = prepare_single_sample(sample_dict, bundle["feature_cols"], bundle["numeric_cols"])
    probs = pipeline.predict_proba(sample_df)[0]
    class_names = bundle["class_names"]

    if len(class_names) == 2:
        pred_idx = 1 if probs[1] >= threshold else 0
    else:
        pred_idx = int(np.argmax(probs))

    return {
        "predicted_class": class_names[pred_idx],
        "probabilities": {cls: safe_float(p) for cls, p in zip(class_names, probs)},
    }
