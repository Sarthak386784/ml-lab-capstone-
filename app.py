"""
ML Lab — Academic Machine Learning Capstone Application.

Runs locally on Flask (default http://127.0.0.1:5000) and connects the
modular Scikit-learn pipelines in modules/ with a clean interactive workbench UI.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, Dict

from flask import Flask, jsonify, request, send_from_directory

from modules.clustering import run_clustering
from modules.evaluation import compare_models
from modules.logistic_regression import (
    evaluate_threshold_shift,
    predict_single_logistic,
    train_logistic_regression,
)
from modules.pca import run_pca_analysis
from modules.preprocessing import PreprocessingConfig, preview_preprocessing_effect
from modules.regression import predict_single_regression, train_and_evaluate_regressor
from modules.supervised import predict_single_classification, train_and_evaluate_classifier
from utils.helpers import (
    ASSETS_DIR,
    DATASETS_DIR,
    DatasetValidationError,
    list_sample_datasets,
    load_csv_safely,
    summarize_dataframe,
    to_serializable,
    validate_target_and_features,
)

app = Flask(__name__, static_folder=str(ASSETS_DIR), static_url_path="/assets")

# In-memory workspace state keyed by session token (safe for local multi-tab usage)
STATE_STORE: Dict[str, Dict[str, Any]] = {}


def _get_session_state(session_id: str) -> Dict[str, Any]:
    if session_id not in STATE_STORE:
        STATE_STORE[session_id] = {
            "df": None,
            "dataset_name": None,
            "clf_bundle": None,
            "reg_bundle": None,
            "log_bundle": None,
        }
    return STATE_STORE[session_id]


def _extract_prep_config(payload: Dict[str, Any]) -> PreprocessingConfig:
    prep = payload.get("preprocessing", {}) or {}
    return PreprocessingConfig(
        numeric_impute=prep.get("numeric_impute", "median"),
        categorical_impute=prep.get("categorical_impute", "most_frequent"),
        scaling=prep.get("scaling", "standard"),
        encoding=prep.get("encoding", "onehot"),
        test_size=min(0.45, max(0.1, float(prep.get("test_size", 0.2)))),
        random_state=int(prep.get("random_state", 42)),
        stratify=bool(prep.get("stratify", True)),
    )


def _require_df(session_id: str):
    state = _get_session_state(session_id)
    if state["df"] is None:
        raise DatasetValidationError("No dataset loaded yet. Select a sample dataset or upload a CSV first.")
    return state, state["df"]


@app.route("/")
def index():
    return send_from_directory(ASSETS_DIR, "index.html")


@app.route("/api/datasets", methods=["GET"])
def api_list_datasets():
    return jsonify({"datasets": list_sample_datasets()})


@app.route("/api/datasets/load", methods=["POST"])
def api_load_sample_dataset():
    try:
        payload = request.get_json(force=True) or {}
        session_id = payload.get("session_id") or str(uuid.uuid4())
        filename = Path(payload.get("filename", "")).name
        if not filename:
            raise DatasetValidationError("Please specify a sample dataset filename.")

        df = load_csv_safely(DATASETS_DIR / filename, filename=filename)
        state = _get_session_state(session_id)
        state["df"] = df
        state["dataset_name"] = filename
        state["clf_bundle"] = None
        state["reg_bundle"] = None
        state["log_bundle"] = None

        return jsonify({
            "session_id": session_id,
            "dataset_name": filename,
            "summary": summarize_dataframe(df),
        })
    except (DatasetValidationError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Unexpected error loading dataset: {exc}"}), 500


@app.route("/api/datasets/upload", methods=["POST"])
def api_upload_dataset():
    try:
        session_id = request.form.get("session_id") or str(uuid.uuid4())
        if "file" not in request.files:
            raise DatasetValidationError("No file field found in upload request.")
        file_obj = request.files["file"]
        filename = Path(file_obj.filename or "uploaded.csv").name
        if not filename.lower().endswith(".csv"):
            raise DatasetValidationError("Only .csv files are supported.")

        df = load_csv_safely(file_obj.stream, filename=filename)
        state = _get_session_state(session_id)
        state["df"] = df
        state["dataset_name"] = filename
        state["clf_bundle"] = None
        state["reg_bundle"] = None
        state["log_bundle"] = None

        return jsonify({
            "session_id": session_id,
            "dataset_name": filename,
            "summary": summarize_dataframe(df),
        })
    except (DatasetValidationError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Failed to parse uploaded CSV: {exc}"}), 500


@app.route("/api/preprocessing/preview", methods=["POST"])
def api_preview_preprocessing():
    try:
        payload = request.get_json(force=True) or {}
        _, df = _require_df(payload.get("session_id", "default"))
        task = payload.get("task", "classification")
        target_col = payload.get("target_col") or None
        feature_cols, target_col = validate_target_and_features(
            df, target_col, payload.get("feature_cols"), task
        )
        cfg = _extract_prep_config(payload)
        result = preview_preprocessing_effect(df, feature_cols, target_col, task, cfg)
        return jsonify(to_serializable(result))
    except (DatasetValidationError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Preprocessing error: {exc}"}), 500


@app.route("/api/supervised/train", methods=["POST"])
def api_train_supervised():
    try:
        payload = request.get_json(force=True) or {}
        state, df = _require_df(payload.get("session_id", "default"))
        feature_cols, target_col = validate_target_and_features(
            df, payload.get("target_col"), payload.get("feature_cols"), "classification"
        )
        cfg = _extract_prep_config(payload)
        bundle = train_and_evaluate_classifier(
            df=df,
            feature_cols=feature_cols,
            target_col=target_col,
            algorithm=payload.get("algorithm", "random_forest"),
            params=payload.get("params", {}),
            prep_config=cfg,
            cv_folds=int(payload.get("cv_folds", 5)),
        )
        state["clf_bundle"] = bundle
        return jsonify({
            "metrics": bundle["metrics"],
            "classification_report": bundle["classification_report"],
            "class_names": bundle["class_names"],
            "train_rows": bundle["train_rows"],
            "test_rows": bundle["test_rows"],
            "feature_cols": bundle["feature_cols"],
            "plots": bundle["plots"],
        })
    except (DatasetValidationError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Classification training failed: {exc}"}), 500


@app.route("/api/supervised/predict", methods=["POST"])
def api_predict_supervised():
    try:
        payload = request.get_json(force=True) or {}
        state = _get_session_state(payload.get("session_id", "default"))
        if not state.get("clf_bundle"):
            raise ValueError("Train a supervised classification model first.")
        result = predict_single_classification(state["clf_bundle"], payload.get("sample", {}))
        return jsonify(to_serializable(result))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500


@app.route("/api/regression/train", methods=["POST"])
def api_train_regression():
    try:
        payload = request.get_json(force=True) or {}
        state, df = _require_df(payload.get("session_id", "default"))
        feature_cols, target_col = validate_target_and_features(
            df, payload.get("target_col"), payload.get("feature_cols"), "regression"
        )
        cfg = _extract_prep_config(payload)
        bundle = train_and_evaluate_regressor(
            df=df,
            feature_cols=feature_cols,
            target_col=target_col,
            algorithm=payload.get("algorithm", "linear"),
            params=payload.get("params", {}),
            prep_config=cfg,
            cv_folds=int(payload.get("cv_folds", 5)),
        )
        state["reg_bundle"] = bundle
        return jsonify({
            "metrics": bundle["metrics"],
            "coefficients": bundle["coefficients"],
            "train_rows": bundle["train_rows"],
            "test_rows": bundle["test_rows"],
            "feature_cols": bundle["feature_cols"],
            "plots": bundle["plots"],
        })
    except (DatasetValidationError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Regression training failed: {exc}"}), 500


@app.route("/api/regression/predict", methods=["POST"])
def api_predict_regression():
    try:
        payload = request.get_json(force=True) or {}
        state = _get_session_state(payload.get("session_id", "default"))
        if not state.get("reg_bundle"):
            raise ValueError("Train a regression model first.")
        result = predict_single_regression(state["reg_bundle"], payload.get("sample", {}))
        return jsonify(to_serializable(result))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500


@app.route("/api/logistic/train", methods=["POST"])
def api_train_logistic():
    try:
        payload = request.get_json(force=True) or {}
        state, df = _require_df(payload.get("session_id", "default"))
        feature_cols, target_col = validate_target_and_features(
            df, payload.get("target_col"), payload.get("feature_cols"), "classification"
        )
        cfg = _extract_prep_config(payload)
        bundle = train_logistic_regression(
            df=df,
            feature_cols=feature_cols,
            target_col=target_col,
            params=payload.get("params", {}),
            prep_config=cfg,
        )
        state["log_bundle"] = bundle
        return jsonify({
            "metrics": bundle["metrics"],
            "odds_table": bundle["odds_table"],
            "class_names": bundle["class_names"],
            "train_rows": bundle["train_rows"],
            "test_rows": bundle["test_rows"],
            "feature_cols": bundle["feature_cols"],
            "plots": bundle["plots"],
        })
    except (DatasetValidationError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Logistic Regression failed: {exc}"}), 500


@app.route("/api/logistic/threshold", methods=["POST"])
def api_logistic_threshold():
    try:
        payload = request.get_json(force=True) or {}
        state = _get_session_state(payload.get("session_id", "default"))
        if not state.get("log_bundle"):
            raise ValueError("Train Logistic Regression first before adjusting the threshold.")
        result = evaluate_threshold_shift(state["log_bundle"], float(payload.get("threshold", 0.5)))
        return jsonify(to_serializable(result))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Threshold update failed: {exc}"}), 500


@app.route("/api/logistic/predict", methods=["POST"])
def api_logistic_predict():
    try:
        payload = request.get_json(force=True) or {}
        state = _get_session_state(payload.get("session_id", "default"))
        if not state.get("log_bundle"):
            raise ValueError("Train Logistic Regression first.")
        result = predict_single_logistic(
            state["log_bundle"],
            payload.get("sample", {}),
            threshold=float(payload.get("threshold", 0.5)),
        )
        return jsonify(to_serializable(result))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500


@app.route("/api/clustering/run", methods=["POST"])
def api_run_clustering():
    try:
        payload = request.get_json(force=True) or {}
        _, df = _require_df(payload.get("session_id", "default"))
        feature_cols, _ = validate_target_and_features(
            df, None, payload.get("feature_cols"), "unsupervised"
        )
        cfg = _extract_prep_config(payload)
        result = run_clustering(
            df=df,
            feature_cols=feature_cols,
            algorithm=payload.get("algorithm", "kmeans"),
            params=payload.get("params", {}),
            prep_config=cfg,
        )
        return jsonify(to_serializable(result))
    except (DatasetValidationError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Clustering failed: {exc}"}), 500


@app.route("/api/pca/run", methods=["POST"])
def api_run_pca():
    try:
        payload = request.get_json(force=True) or {}
        _, df = _require_df(payload.get("session_id", "default"))
        feature_cols, _ = validate_target_and_features(
            df, payload.get("color_col") or None, payload.get("feature_cols"), "unsupervised"
        )
        cfg = _extract_prep_config(payload)
        result = run_pca_analysis(
            df=df,
            feature_cols=feature_cols,
            n_components=int(payload.get("n_components", 2)),
            color_col=payload.get("color_col") or None,
            prep_config=cfg,
        )
        return jsonify(to_serializable(result))
    except (DatasetValidationError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"PCA analysis failed: {exc}"}), 500


@app.route("/api/evaluation/compare", methods=["POST"])
def api_compare_models():
    try:
        payload = request.get_json(force=True) or {}
        _, df = _require_df(payload.get("session_id", "default"))
        task = payload.get("task", "classification")
        feature_cols, target_col = validate_target_and_features(
            df, payload.get("target_col"), payload.get("feature_cols"), task
        )
        cfg = _extract_prep_config(payload)
        result = compare_models(
            df=df,
            feature_cols=feature_cols,
            target_col=target_col,
            task=task,
            selected_models=payload.get("selected_models"),
            prep_config=cfg,
            cv_folds=int(payload.get("cv_folds", 5)),
        )
        return jsonify(to_serializable(result))
    except (DatasetValidationError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Model comparison failed: {exc}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port, debug=False)
