"""
Dimensionality Reduction Module — Principal Component Analysis (PCA).

Provides:
- Scree & cumulative explained variance analysis
- 2D principal component projection (optionally colored by a target/label column)
- Feature loadings heatmap
- Reconstruction Mean Squared Error (information loss measurement)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error

from modules.preprocessing import PreprocessingConfig, build_preprocessor, extract_feature_names
from utils.helpers import safe_float, to_serializable
from utils.visualization import (
    plot_cluster_scatter,
    plot_pca_loadings_heatmap,
    plot_pca_scree,
)


def run_pca_analysis(
    df: pd.DataFrame,
    feature_cols: List[str],
    n_components: int = 2,
    color_col: Optional[str] = None,
    prep_config: Optional[PreprocessingConfig] = None,
) -> Dict[str, Any]:
    """Fit PCA on preprocessed feature matrix and compute variance, loadings, and reconstruction error."""
    cfg = prep_config or PreprocessingConfig(scaling="standard")
    X_raw = df[feature_cols].copy()

    preprocessor, _, _ = build_preprocessor(X_raw, cfg)
    X_scaled = preprocessor.fit_transform(X_raw)
    feat_names = extract_feature_names(preprocessor, feature_cols)

    max_comps = min(X_scaled.shape[0], X_scaled.shape[1])
    if max_comps < 2:
        raise ValueError("PCA requires at least 2 transformed features and 2 samples.")

    k = min(max(1, int(n_components)), max_comps)

    # Full PCA for scree plot across all components
    pca_full = PCA(n_components=max_comps, random_state=cfg.random_state)
    pca_full.fit(X_scaled)
    exp_ratio = pca_full.explained_variance_ratio_
    cum_ratio = np.cumsum(exp_ratio)

    # Requested k-component PCA
    pca_k = PCA(n_components=k, random_state=cfg.random_state)
    X_proj = pca_k.fit_transform(X_scaled)
    X_reconstructed = pca_k.inverse_transform(X_proj)
    recon_mse = float(mean_squared_error(X_scaled, X_reconstructed))

    scree_plot = plot_pca_scree(exp_ratio[:15], cum_ratio[:15])

    # Loadings table (features x selected components)
    comp_labels = [f"PC{i+1}" for i in range(k)]
    loadings_df = pd.DataFrame(
        pca_k.components_.T,
        index=feat_names,
        columns=comp_labels,
    )
    # Limit heatmap rows to top 15 most influential features for readability
    top_idx = loadings_df.abs().max(axis=1).sort_values(ascending=False).head(15).index
    loadings_plot = plot_pca_loadings_heatmap(loadings_df.loc[top_idx])

    # 2D scatter plot using PC1 & PC2
    scatter_plot = None
    if k >= 2:
        if color_col and color_col in df.columns and df[color_col].nunique() <= 12:
            codes, uniques = pd.factorize(df[color_col].astype(str))
            title = f"PCA 2D Projection (Colored by {color_col})"
        else:
            codes = np.zeros(len(X_proj), dtype=int)
            title = "PCA 2D Projection (PC1 vs PC2)"
        scatter_plot = plot_cluster_scatter(
            X_proj[:, :2],
            codes,
            title=title,
            xlabel=f"PC1 ({pca_k.explained_variance_ratio_[0]*100:.2f}% variance)",
            ylabel=f"PC2 ({pca_k.explained_variance_ratio_[1]*100:.2f}% variance)",
        )

    variance_table = [
        {
            "component": f"PC{i+1}",
            "eigenvalue": safe_float(pca_full.explained_variance_[i]),
            "explained_variance_pct": round(float(exp_ratio[i] * 100), 2),
            "cumulative_variance_pct": round(float(cum_ratio[i] * 100), 2),
        }
        for i in range(min(max_comps, 15))
    ]

    return {
        "metrics": {
            "n_components_selected": k,
            "original_dimensions": int(X_scaled.shape[1]),
            "total_variance_retained_pct": round(float(np.sum(pca_k.explained_variance_ratio_) * 100), 2),
            "reconstruction_mse": safe_float(recon_mse),
        },
        "variance_table": to_serializable(variance_table),
        "plots": {
            "scree": scree_plot,
            "scatter": scatter_plot,
            "loadings": loadings_plot,
        },
    }
