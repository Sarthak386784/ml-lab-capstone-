"""
Visualization utilities using Matplotlib and Seaborn.
Generates clean, publication-grade charts as base64-encoded PNG strings
for live web rendering and optional saving to assets/.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")  # Thread-safe, headless backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram

sns.set_theme(style="whitegrid", palette="deep", font_scale=0.95)
PALETTE = ["#2563eb", "#0d9488", "#d97706", "#dc2626", "#7c3aed", "#059669", "#db2777"]


def _fig_to_base64(fig: plt.Figure, save_path: Optional[Path] = None) -> str:
    """Render a Matplotlib figure to base64 data URI and close it to prevent memory leaks."""
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor="white")
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    title: str = "Confusion Matrix",
    save_path: Optional[Path] = None,
) -> str:
    fig, ax = plt.subplots(figsize=(5.5, 4.4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=False,
        linewidths=0.6,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontweight="bold")
    ax.set_ylabel("True Label", fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=10)
    return _fig_to_base64(fig, save_path)


def plot_roc_curves(
    curves: List[Dict],
    title: str = "ROC Curve",
    save_path: Optional[Path] = None,
) -> str:
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    for idx, c in enumerate(curves):
        color = PALETTE[idx % len(PALETTE)]
        ax.plot(c["fpr"], c["tpr"], lw=2.0, color=color, label=f"{c['label']} (AUC = {c['auc']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", lw=1.2, label="Random Baseline")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    return _fig_to_base64(fig, save_path)


def plot_precision_recall_curve(
    precision: np.ndarray,
    recall: np.ndarray,
    ap_score: float,
    title: str = "Precision-Recall Curve",
    save_path: Optional[Path] = None,
) -> str:
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.plot(recall, precision, lw=2.2, color="#0d9488", label=f"AP = {ap_score:.3f}")
    ax.fill_between(recall, precision, alpha=0.12, color="#0d9488")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall", fontweight="bold")
    ax.set_ylabel("Precision", fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=10)
    ax.legend(loc="lower left", frameon=True)
    return _fig_to_base64(fig, save_path)


def plot_feature_importance(
    names: Sequence[str],
    values: Sequence[float],
    title: str = "Feature Importance",
    xlabel: str = "Importance Score",
    top_n: int = 12,
    save_path: Optional[Path] = None,
) -> str:
    pairs = sorted(zip(names, values), key=lambda x: abs(x[1]), reverse=True)[:top_n]
    pairs = list(reversed(pairs))
    labels = [p[0] for p in pairs]
    scores = [p[1] for p in pairs]
    colors = ["#2563eb" if v >= 0 else "#dc2626" for v in scores]

    fig, ax = plt.subplots(figsize=(6.2, max(3.6, 0.36 * len(labels) + 1.2)))
    ax.barh(labels, scores, color=colors, edgecolor="none", height=0.65)
    ax.axvline(0, color="#64748b", lw=0.8)
    ax.set_xlabel(xlabel, fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=10)
    return _fig_to_base64(fig, save_path)


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Actual vs. Predicted Values",
    save_path: Optional[Path] = None,
) -> str:
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.scatter(y_true, y_pred, alpha=0.68, color="#2563eb", edgecolors="white", linewidth=0.5, s=42)
    low = float(min(np.min(y_true), np.min(y_pred)))
    high = float(max(np.max(y_true), np.max(y_pred)))
    ax.plot([low, high], [low, high], "--", color="#dc2626", lw=1.6, label="Ideal Fit (y = x)")
    ax.set_xlabel("Actual Target", fontweight="bold")
    ax.set_ylabel("Predicted Target", fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=10)
    ax.legend(frameon=True)
    return _fig_to_base64(fig, save_path)


def plot_residuals(
    y_pred: np.ndarray,
    residuals: np.ndarray,
    title: str = "Residual Diagnostic Plot",
    save_path: Optional[Path] = None,
) -> str:
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.scatter(y_pred, residuals, alpha=0.68, color="#0d9488", edgecolors="white", linewidth=0.5, s=42)
    ax.axhline(0.0, linestyle="--", color="#dc2626", lw=1.5)
    ax.set_xlabel("Predicted Value", fontweight="bold")
    ax.set_ylabel("Residual (Actual - Predicted)", fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=10)
    return _fig_to_base64(fig, save_path)


def plot_sigmoid_decision_curve(
    z_values: np.ndarray,
    probs: np.ndarray,
    y_true: np.ndarray,
    threshold: float = 0.5,
    title: str = "Logistic Sigmoid Probability Curve",
    save_path: Optional[Path] = None,
) -> str:
    fig, ax = plt.subplots(figsize=(6.0, 4.3))
    z_grid = np.linspace(min(float(np.min(z_values)), -6.0), max(float(np.max(z_values)), 6.0), 300)
    sig_grid = 1.0 / (1.0 + np.exp(-np.clip(z_grid, -30, 30)))

    ax.plot(z_grid, sig_grid, color="#2563eb", lw=2.2, label="Sigmoid σ(z)")
    ax.scatter(
        z_values[y_true == 0],
        probs[y_true == 0],
        color="#d97706",
        alpha=0.65,
        s=32,
        label="Class 0 (Actual)",
    )
    ax.scatter(
        z_values[y_true == 1],
        probs[y_true == 1],
        color="#059669",
        alpha=0.65,
        s=32,
        label="Class 1 (Actual)",
    )
    ax.axhline(threshold, color="#dc2626", linestyle="--", lw=1.4, label=f"Threshold = {threshold:.2f}")
    ax.set_xlabel("Linear Logit z = wᵀx + b", fontweight="bold")
    ax.set_ylabel("Predicted Probability P(y=1 | x)", fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=10)
    ax.legend(loc="best", fontsize=8.5, frameon=True)
    return _fig_to_base64(fig, save_path)


def plot_elbow_silhouette(
    k_values: Sequence[int],
    inertias: Sequence[float],
    silhouettes: Sequence[float],
    save_path: Optional[Path] = None,
) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
    ax1.plot(k_values, inertias, marker="o", color="#2563eb", lw=2.0)
    ax1.set_xlabel("Number of Clusters (k)", fontweight="bold")
    ax1.set_ylabel("Inertia (WCSS)", fontweight="bold")
    ax1.set_title("Elbow Method", fontweight="bold")

    ax2.plot(k_values, silhouettes, marker="s", color="#0d9488", lw=2.0)
    ax2.set_xlabel("Number of Clusters (k)", fontweight="bold")
    ax2.set_ylabel("Silhouette Score", fontweight="bold")
    ax2.set_title("Silhouette Analysis", fontweight="bold")
    return _fig_to_base64(fig, save_path)


def plot_cluster_scatter(
    coords_2d: np.ndarray,
    labels: np.ndarray,
    centroids_2d: Optional[np.ndarray] = None,
    title: str = "Cluster Projection (2D PCA)",
    xlabel: str = "PC 1",
    ylabel: str = "PC 2",
    save_path: Optional[Path] = None,
) -> str:
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    unique_labels = sorted(np.unique(labels))
    for idx, lbl in enumerate(unique_labels):
        mask = labels == lbl
        if lbl == -1:
            ax.scatter(
                coords_2d[mask, 0],
                coords_2d[mask, 1],
                c="#64748b",
                marker="x",
                s=42,
                alpha=0.75,
                label="Noise (-1)",
            )
        else:
            color = PALETTE[idx % len(PALETTE)]
            ax.scatter(
                coords_2d[mask, 0],
                coords_2d[mask, 1],
                c=color,
                s=46,
                alpha=0.78,
                edgecolors="white",
                linewidth=0.5,
                label=f"Cluster {lbl}",
            )

    if centroids_2d is not None and len(centroids_2d) > 0:
        ax.scatter(
            centroids_2d[:, 0],
            centroids_2d[:, 1],
            c="#111827",
            marker="*",
            s=190,
            edgecolors="white",
            linewidth=0.8,
            label="Centroids",
        )

    ax.set_xlabel(xlabel, fontweight="bold")
    ax.set_ylabel(ylabel, fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=10)
    ax.legend(loc="best", fontsize=8.5, frameon=True)
    return _fig_to_base64(fig, save_path)


def plot_dendrogram(
    linkage_matrix: np.ndarray,
    title: str = "Hierarchical Clustering Dendrogram",
    save_path: Optional[Path] = None,
) -> str:
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    dendrogram(
        linkage_matrix,
        truncate_mode="lastp",
        p=24,
        leaf_rotation=45.0,
        leaf_font_size=8.5,
        show_contracted=True,
        ax=ax,
    )
    ax.set_xlabel("Cluster Size / Sample Index", fontweight="bold")
    ax.set_ylabel("Linkage Distance", fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=10)
    return _fig_to_base64(fig, save_path)


def plot_pca_scree(
    explained_ratio: np.ndarray,
    cumulative_ratio: np.ndarray,
    save_path: Optional[Path] = None,
) -> str:
    comps = np.arange(1, len(explained_ratio) + 1)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.bar(comps, explained_ratio * 100, alpha=0.75, color="#2563eb", label="Individual Variance (%)")
    ax.plot(
        comps,
        cumulative_ratio * 100,
        marker="o",
        color="#dc2626",
        lw=2.0,
        label="Cumulative Variance (%)",
    )
    ax.axhline(90, linestyle="--", color="#64748b", lw=1.1, label="90% Threshold")
    ax.set_xticks(comps)
    ax.set_xlabel("Principal Component", fontweight="bold")
    ax.set_ylabel("Explained Variance (%)", fontweight="bold")
    ax.set_title("PCA Scree & Cumulative Variance Plot", fontweight="bold", pad=10)
    ax.legend(loc="best", fontsize=8.5, frameon=True)
    return _fig_to_base64(fig, save_path)


def plot_pca_loadings_heatmap(
    loadings_df: pd.DataFrame,
    title: str = "PCA Component Loadings",
    save_path: Optional[Path] = None,
) -> str:
    fig, ax = plt.subplots(figsize=(max(5.8, 0.9 * loadings_df.shape[1] + 2.0), max(4.0, 0.38 * loadings_df.shape[0] + 1.4)))
    sns.heatmap(
        loadings_df,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0.0,
        linewidths=0.4,
        ax=ax,
    )
    ax.set_title(title, fontweight="bold", pad=10)
    return _fig_to_base64(fig, save_path)


def plot_model_comparison(
    model_names: Sequence[str],
    metric_scores: Sequence[float],
    metric_label: str,
    title: str = "Model Benchmark Comparison",
    save_path: Optional[Path] = None,
) -> str:
    order = np.argsort(metric_scores)
    sorted_names = [model_names[i] for i in order]
    sorted_scores = [metric_scores[i] for i in order]

    fig, ax = plt.subplots(figsize=(6.5, max(3.6, 0.45 * len(sorted_names) + 1.2)))
    bars = ax.barh(sorted_names, sorted_scores, color="#2563eb", height=0.6)
    for bar, val in zip(bars, sorted_scores):
        ax.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2,
            f" {val:.4f}",
            va="center",
            fontsize=8.5,
            color="#1e293b",
        )
    ax.set_xlabel(metric_label, fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=10)
    return _fig_to_base64(fig, save_path)
