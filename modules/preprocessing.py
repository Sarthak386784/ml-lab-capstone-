"""
Leak-free preprocessing pipelines using Scikit-learn ColumnTransformer & Pipeline.

Key design principle:
- All statistics (imputation medians/means/modes, scaling parameters, one-hot categories)
  are NEVER computed on the full dataset before splitting.
- Train/test splitting happens first; transformers are wrapped inside a scikit-learn
  Pipeline so `.fit()` only sees training folds (both for holdout and cross-validation).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)


@dataclass
class PreprocessingConfig:
    numeric_impute: str = "median"       # 'mean', 'median', 'most_frequent'
    categorical_impute: str = "most_frequent"  # 'most_frequent', 'constant'
    scaling: str = "standard"            # 'standard', 'minmax', 'robust', 'none'
    encoding: str = "onehot"             # 'onehot', 'ordinal'
    test_size: float = 0.2
    random_state: int = 42
    stratify: bool = True


def _make_scaler(name: str) -> Any:
    mapping = {
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler(),
        "none": "passthrough",
    }
    return mapping.get(name, StandardScaler())


def _make_onehot_encoder() -> OneHotEncoder:
    """Create OneHotEncoder compatible across scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # Older scikit-learn fallback
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(
    X: pd.DataFrame,
    config: Optional[PreprocessingConfig] = None,
) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """
    Build an unfitted ColumnTransformer for numeric and categorical features.
    Returns (preprocessor, numeric_cols, categorical_cols).
    """
    cfg = config or PreprocessingConfig()
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    transformers = []

    if numeric_cols:
        num_steps = [
            ("imputer", SimpleImputer(strategy=cfg.numeric_impute)),
        ]
        scaler = _make_scaler(cfg.scaling)
        if scaler != "passthrough":
            num_steps.append(("scaler", scaler))
        transformers.append(("num", Pipeline(num_steps), numeric_cols))

    if categorical_cols:
        fill_kwargs = {"fill_value": "Missing"} if cfg.categorical_impute == "constant" else {}
        if cfg.encoding == "ordinal":
            encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        else:
            encoder = _make_onehot_encoder()
        cat_steps = [
            ("imputer", SimpleImputer(strategy=cfg.categorical_impute, **fill_kwargs)),
            ("encoder", encoder),
        ]
        transformers.append(("cat", Pipeline(cat_steps), categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return preprocessor, numeric_cols, categorical_cols


def split_dataset(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    task: str,
    config: Optional[PreprocessingConfig] = None,
) -> Dict[str, Any]:
    """
    Split features & target cleanly before fitting any transformer.
    Drops rows where the target itself is missing.
    For classification, also fits a LabelEncoder on training labels cleanly.
    """
    cfg = config or PreprocessingConfig()
    clean_df = df[feature_cols + [target_col]].dropna(subset=[target_col]).copy()

    if len(clean_df) < 12:
        raise ValueError("Too few non-missing target rows remaining to perform train/test split.")

    X = clean_df[feature_cols]
    y_raw = clean_df[target_col]

    label_encoder: Optional[LabelEncoder] = None
    class_names: Optional[List[str]] = None

    if task == "classification":
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y_raw.astype(str))
        class_names = [str(c) for c in label_encoder.classes_]

        # Ensure stratification is feasible (every class needs >= 2 samples)
        counts = np.bincount(y_encoded)
        can_stratify = cfg.stratify and np.all(counts >= 2)
        stratify_arr = y_encoded if can_stratify else None
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y_encoded,
            test_size=cfg.test_size,
            random_state=cfg.random_state,
            stratify=stratify_arr,
        )
    else:
        y_numeric = pd.to_numeric(y_raw, errors="coerce")
        valid_mask = ~y_numeric.isna()
        X = X.loc[valid_mask]
        y_numeric = y_numeric.loc[valid_mask].to_numpy(dtype=float)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y_numeric,
            test_size=cfg.test_size,
            random_state=cfg.random_state,
        )

    preprocessor, numeric_cols, categorical_cols = build_preprocessor(X_train, cfg)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "label_encoder": label_encoder,
        "class_names": class_names,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }


def extract_feature_names(preprocessor: ColumnTransformer, input_features: List[str]) -> List[str]:
    """Safely extract transformed output feature names from a fitted ColumnTransformer."""
    try:
        names = preprocessor.get_feature_names_out()
        return [n.replace("num__", "").replace("cat__", "") for n in names]
    except Exception:
        return list(input_features)


def prepare_single_sample(
    sample_dict: Dict[str, Any],
    feature_cols: List[str],
    numeric_cols: List[str],
) -> pd.DataFrame:
    """Convert user-submitted single-sample form inputs into a typed 1-row DataFrame."""
    row: Dict[str, Any] = {}
    for col in feature_cols:
        val = sample_dict.get(col)
        if val is None or str(val).strip() == "":
            row[col] = np.nan
        elif col in numeric_cols:
            try:
                row[col] = float(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Feature '{col}' expects a numeric value, got '{val}'.") from exc
        else:
            row[col] = str(val).strip()
    return pd.DataFrame([row], columns=feature_cols)


def preview_preprocessing_effect(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: Optional[str],
    task: str,
    config: PreprocessingConfig,
) -> Dict[str, Any]:
    """
    Demonstrate preprocessing safely: fit ColumnTransformer ONLY on X_train,
    transform X_train & X_test, and report shapes & transformed feature names.
    """
    if task in {"classification", "regression"} and target_col:
        split_data = split_dataset(df, feature_cols, target_col, task, config)
        prep = split_data["preprocessor"]
        X_train_t = prep.fit_transform(split_data["X_train"])
        X_test_t = prep.transform(split_data["X_test"])
        feat_names = extract_feature_names(prep, feature_cols)
        return {
            "train_rows": split_data["train_rows"],
            "test_rows": split_data["test_rows"],
            "raw_feature_count": len(feature_cols),
            "transformed_feature_count": int(X_train_t.shape[1]),
            "transformed_feature_names": feat_names,
            "numeric_cols": split_data["numeric_cols"],
            "categorical_cols": split_data["categorical_cols"],
            "sample_transformed_rows": np.round(X_train_t[:5], 4).tolist(),
            "leakage_note": (
                "Imputer, encoder, and scaler were fit exclusively on X_train "
                f"({split_data['train_rows']} rows) and then applied to X_test ({split_data['test_rows']} rows)."
            ),
        }

    # Unsupervised mode (no target split, fit on selected features)
    X = df[feature_cols].copy()
    prep, num_cols, cat_cols = build_preprocessor(X, config)
    X_t = prep.fit_transform(X)
    feat_names = extract_feature_names(prep, feature_cols)
    return {
        "train_rows": int(len(X)),
        "test_rows": 0,
        "raw_feature_count": len(feature_cols),
        "transformed_feature_count": int(X_t.shape[1]),
        "transformed_feature_names": feat_names,
        "numeric_cols": num_cols,
        "categorical_cols": cat_cols,
        "sample_transformed_rows": np.round(X_t[:5], 4).tolist(),
        "leakage_note": "Unsupervised transformation applied across selected feature matrix.",
    }
