"""
Utility helpers for dataset loading, validation, EDA summaries,
and safe JSON serialization across the ML Lab application.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"
ASSETS_DIR = BASE_DIR / "assets"

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB safety limit
MIN_ROWS_REQUIRED = 15


class DatasetValidationError(ValueError):
    """Raised when an uploaded or selected dataset fails structural validation."""


def list_sample_datasets() -> List[Dict[str, str]]:
    """Return metadata for built-in CSV datasets inside the datasets/ folder."""
    descriptions = {
        "loan_approval.csv": "Binary classification (mixed numeric/categorical + missing values)",
        "iris.csv": "Multiclass classification (3 iris species, 4 numeric features)",
        "housing_prices.csv": "Regression (predict house price from area, rooms, age, location)",
        "mall_customers.csv": "Unsupervised clustering & PCA (customer income & spending segments)",
        "wine_features.csv": "Multiclass classification & PCA (13 chemical wine attributes)",
    }
    if not DATASETS_DIR.exists():
        return []

    datasets = []
    for path in sorted(DATASETS_DIR.glob("*.csv")):
        datasets.append(
            {
                "filename": path.name,
                "description": descriptions.get(path.name, "Custom CSV dataset"),
                "size_kb": f"{path.stat().st_size / 1024:.1f} KB",
            }
        )
    return datasets


def load_csv_safely(source: Any, filename: str = "dataset.csv") -> pd.DataFrame:
    """
    Load a CSV from a file path or file-like byte stream with graceful error handling.
    Validates non-empty content, column uniqueness, and minimum row count.
    """
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise DatasetValidationError(f"Dataset file '{path.name}' was not found.")
            df = pd.read_csv(path)
        else:
            raw = source.read()
            if isinstance(raw, str):
                raw_bytes = raw.encode("utf-8", errors="replace")
            else:
                raw_bytes = raw
            if len(raw_bytes) == 0:
                raise DatasetValidationError(f"Uploaded file '{filename}' is empty.")
            if len(raw_bytes) > MAX_UPLOAD_BYTES:
                raise DatasetValidationError("File exceeds the 15 MB size limit.")
            # Try utf-8 first, fallback to latin-1
            try:
                text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                text = raw_bytes.decode("latin-1")
            df = pd.read_csv(io.StringIO(text))
    except DatasetValidationError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise DatasetValidationError("The CSV file contains no data or headers.") from exc
    except pd.errors.ParserError as exc:
        raise DatasetValidationError(f"Malformed CSV format: {exc}") from exc
    except Exception as exc:
        raise DatasetValidationError(f"Unable to read CSV '{filename}': {exc}") from exc

    return validate_dataframe(df)


def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate basic structural integrity of a loaded DataFrame."""
    if df is None or df.empty:
        raise DatasetValidationError("Dataset has 0 rows.")
    if df.shape[1] < 2:
        raise DatasetValidationError("Dataset must contain at least 2 columns.")
    if df.shape[0] < MIN_ROWS_REQUIRED:
        raise DatasetValidationError(
            f"Dataset must have at least {MIN_ROWS_REQUIRED} rows for reliable splitting/modeling (found {df.shape[0]})."
        )

    # Clean column names while preserving readability
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise DatasetValidationError("Dataset contains duplicate column names.")

    # Drop columns that are 100% NaN
    all_null_cols = [c for c in df.columns if df[c].isna().all()]
    if all_null_cols:
        df = df.drop(columns=all_null_cols)
        if df.shape[1] < 2:
            raise DatasetValidationError("Fewer than 2 non-empty columns remain after dropping empty columns.")

    return df


def suggest_task_type(series: pd.Series) -> str:
    """Heuristically infer whether a target column suits classification or regression."""
    clean = series.dropna()
    if clean.empty:
        return "unknown"
    if (
        pd.api.types.is_bool_dtype(clean)
        or not pd.api.types.is_numeric_dtype(clean)
        or isinstance(clean.dtype, pd.CategoricalDtype)
    ):
        return "classification"
    unique_count = clean.nunique()
    if pd.api.types.is_integer_dtype(clean) and unique_count <= min(15, max(2, len(clean) // 5)):
        return "classification"
    return "regression"


def summarize_dataframe(df: pd.DataFrame, preview_rows: int = 10) -> Dict[str, Any]:
    """Produce a comprehensive EDA summary suitable for UI rendering."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols]
    missing_counts = df.isna().sum()

    columns_meta = []
    for col in df.columns:
        miss = int(missing_counts[col])
        columns_meta.append(
            {
                "name": col,
                "dtype": str(df[col].dtype),
                "kind": "numeric" if col in numeric_cols else "categorical",
                "missing": miss,
                "missing_pct": round((miss / len(df)) * 100, 2),
                "unique": int(df[col].nunique(dropna=True)),
                "suggested_task": suggest_task_type(df[col]),
            }
        )

    numeric_stats: Dict[str, Dict[str, Any]] = {}
    if numeric_cols:
        desc = df[numeric_cols].describe().T
        for col, row in desc.iterrows():
            numeric_stats[col] = {
                "count": int(row["count"]),
                "mean": safe_float(row["mean"]),
                "std": safe_float(row["std"]),
                "min": safe_float(row["min"]),
                "q25": safe_float(row["25%"]),
                "median": safe_float(row["50%"]),
                "q75": safe_float(row["75%"]),
                "max": safe_float(row["max"]),
            }

    preview_df = df.head(preview_rows).replace({np.nan: None})
    preview_records = to_serializable(preview_df.to_dict(orient="records"))

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing": int(missing_counts.sum()),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "columns_meta": columns_meta,
        "numeric_stats": numeric_stats,
        "preview": preview_records,
    }


def safe_float(val: Any, digits: int = 4) -> Optional[float]:
    """Convert numpy/python scalar to rounded float or None if NaN/Inf."""
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, digits)
    except (TypeError, ValueError):
        return None


def to_serializable(obj: Any) -> Any:
    """Recursively convert NumPy/Pandas objects into JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_serializable(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return safe_float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        return safe_float(obj)
    if pd.isna(obj) if not isinstance(obj, (str, bytes, bool, int)) else False:
        return None
    return obj


def validate_target_and_features(
    df: pd.DataFrame,
    target_col: Optional[str],
    feature_cols: Optional[List[str]],
    task: str,
) -> Tuple[List[str], Optional[str]]:
    """
    Validate selected features and target column for a given ML task.
    Tasks: 'classification', 'regression', 'unsupervised'.
    """
    if task in {"classification", "regression"}:
        if not target_col or target_col not in df.columns:
            raise DatasetValidationError("Please select a valid target column.")

    available_features = [c for c in df.columns if c != target_col]
    if feature_cols:
        missing = [c for c in feature_cols if c not in df.columns]
        if missing:
            raise DatasetValidationError(f"Unknown feature column(s): {', '.join(missing)}")
        selected = [c for c in feature_cols if c != target_col]
    else:
        selected = available_features

    if not selected:
        raise DatasetValidationError("At least one feature column must be selected.")

    if task == "classification" and target_col:
        y = df[target_col].dropna()
        n_classes = y.nunique()
        if n_classes < 2:
            raise DatasetValidationError("Classification target must have at least 2 distinct classes.")
        if n_classes > 30:
            raise DatasetValidationError(
                f"Target '{target_col}' has {n_classes} unique values. Select a Regression module or a categorical target."
            )
    elif task == "regression" and target_col:
        if not pd.api.types.is_numeric_dtype(df[target_col]):
            raise DatasetValidationError(
                f"Regression target '{target_col}' must be numeric (found {df[target_col].dtype})."
            )
        if df[target_col].dropna().nunique() < 5:
            raise DatasetValidationError(
                f"Target '{target_col}' has very few unique values for regression; consider Classification."
            )

    return selected, target_col
