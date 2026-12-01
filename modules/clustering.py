"""
Unsupervised Clustering Module.

Implements:
- K-Means Clustering (+ automated Elbow & Silhouette sweep across k=2..max_k)
- Agglomerative Hierarchical Clustering (+ SciPy Linkage Dendrogram)
- DBSCAN Density-Based Clustering (eps, min_samples, noise detection)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from modules.preprocessing import PreprocessingConfig, build_preprocessor
from utils.helpers import safe_float, to_serializable
from utils.visualization import (
    plot_cluster_scatter,
    plot_dendrogram,
    plot_elbow_silhouette,
)


def run_clustering(
    df: pd.DataFrame,
    feature_cols: List[str],
    algorithm: str,
    params: Optional[Dict[str, Any]] = None,
    prep_config: Optional[PreprocessingConfig] = None,
) -> Dict[str, Any]:
    """Preprocess selected features and run K-Means, Agglomerative, or DBSCAN clustering."""
    p = params or {}
    cfg = prep_config or PreprocessingConfig()
    X_raw = df[feature_cols].copy()

    preprocessor, num_cols, cat_cols = build_preprocessor(X_raw, cfg)
    X = preprocessor.fit_transform(X_raw)
    if X.shape[0] < 6:
        raise ValueError("Clustering requires at least 6 samples.")

    algo = algorithm.lower()
    centroids_2d = None
    elbow_plot = None
    dendrogram_plot = None
    inertia_val = None

    # 2D PCA projection purely for visual scatter inspection
    n_proj = min(2, X.shape[1])
    pca_vis = PCA(n_components=n_proj, random_state=cfg.random_state)
    coords = pca_vis.fit_transform(X)
    if n_proj == 1:
        coords = np.column_stack([coords[:, 0], np.zeros(len(coords))])

    if algo == "kmeans":
        n_clusters = min(max(2, int(p.get("n_clusters", 3))), len(X) - 1)
        model = KMeans(n_clusters=n_clusters, n_init=10, random_state=cfg.random_state)
        labels = model.fit_predict(X)
        inertia_val = safe_float(model.inertia_)
        centroids_raw = pca_vis.transform(model.cluster_centers_)
        centroids_2d = (
            np.column_stack([centroids_raw[:, 0], np.zeros(len(centroids_raw))])
            if n_proj == 1
            else centroids_raw
        )

        # Elbow & Silhouette curve sweep
        max_k = min(10, len(X) - 1)
        ks, inertias, sils = [], [], []
        for k in range(2, max_k + 1):
            km = KMeans(n_clusters=k, n_init=10, random_state=cfg.random_state)
            lbls = km.fit_predict(X)
            ks.append(k)
            inertias.append(float(km.inertia_))
            sils.append(float(silhouette_score(X, lbls)))
        if ks:
            elbow_plot = plot_elbow_silhouette(ks, inertias, sils)

    elif algo == "hierarchical":
        n_clusters = min(max(2, int(p.get("n_clusters", 3))), len(X) - 1)
        linkage_method = p.get("linkage", "ward")
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage_method)
        labels = model.fit_predict(X)

        link_matrix = linkage(X, method=linkage_method)
        dendrogram_plot = plot_dendrogram(
            link_matrix, title=f"Hierarchical Dendrogram ({linkage_method.title()} Linkage)"
        )

    elif algo == "dbscan":
        eps = max(0.05, float(p.get("eps", 0.7)))
        min_samples = max(2, int(p.get("min_samples", 5)))
        model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = model.fit_predict(X)
    else:
        raise ValueError(f"Unsupported clustering algorithm: '{algorithm}'")

    # Compute cluster validity indices safely (handle DBSCAN single-cluster or all-noise cases)
    non_noise_mask = labels != -1
    unique_clusters = set(labels[non_noise_mask])
    n_clusters_found = len(unique_clusters)
    noise_count = int(np.sum(labels == -1))

    sil_score = None
    db_score = None
    ch_score = None
    if n_clusters_found >= 2 and np.sum(non_noise_mask) > n_clusters_found:
        X_eval = X[non_noise_mask]
        lbl_eval = labels[non_noise_mask]
        sil_score = safe_float(silhouette_score(X_eval, lbl_eval))
        db_score = safe_float(davies_bouldin_score(X_eval, lbl_eval))
        ch_score = safe_float(calinski_harabasz_score(X_eval, lbl_eval))

    scatter_plot = plot_cluster_scatter(
        coords,
        labels,
        centroids_2d=centroids_2d,
        title=f"{algorithm.upper()} Clusters (2D PCA Projection)",
        xlabel=f"PC 1 ({pca_vis.explained_variance_ratio_[0]*100:.1f}% var)",
        ylabel=f"PC 2 ({pca_vis.explained_variance_ratio_[1]*100:.1f}% var)" if n_proj == 2 else "Component 2 (0)",
    )

    # Cluster profile summary (mean of numeric original columns per cluster)
    profile_df = df[num_cols].copy() if num_cols else pd.DataFrame(index=df.index)
    profile_df["Cluster"] = labels
    counts = profile_df["Cluster"].value_counts().sort_index()
    cluster_summary = []
    for cid, cnt in counts.items():
        row_info: Dict[str, Any] = {
            "cluster": "Noise (-1)" if cid == -1 else f"Cluster {cid}",
            "count": int(cnt),
            "percentage": round((cnt / len(df)) * 100, 1),
        }
        if num_cols:
            sub = profile_df[profile_df["Cluster"] == cid][num_cols].mean()
            for c in num_cols[:6]:
                row_info[f"avg_{c}"] = safe_float(sub[c], 3)
        cluster_summary.append(row_info)

    return {
        "metrics": {
            "clusters_found": n_clusters_found,
            "noise_points": noise_count,
            "silhouette_score": sil_score,
            "davies_bouldin_index": db_score,
            "calinski_harabasz_index": ch_score,
            "inertia": inertia_val,
        },
        "cluster_summary": to_serializable(cluster_summary),
        "plots": {
            "scatter": scatter_plot,
            "elbow_silhouette": elbow_plot,
            "dendrogram": dendrogram_plot,
        },
    }
