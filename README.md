# ML Lab — Interactive Machine Learning Capstone Workbench

An end-to-end, locally runnable **Machine Learning Capstone Application** built with **Python, Flask, and Scikit-learn**. Every model, cross-validation fold, diagnostic plot, and single-sample prediction is computed live using real Scikit-learn estimators wrapped in **data-leakage-free pipelines** (`Pipeline` + `ColumnTransformer`).

---

## 1. Project Structure & Architecture

```text
ml-lab/
│
├── app.py                        # Flask server & REST API endpoints + session workspace state
├── requirements.txt              # Python dependencies
├── README.md                     # Setup, architecture, algorithm guide & viva script
│
├── modules/
│   ├── preprocessing.py          # Train/test split + leak-free ColumnTransformer pipelines
│   ├── supervised.py             # 6 Classifiers, StratifiedKFold CV, ROC/CM/Importance, inference
│   ├── regression.py             # 7 Regressors (incl. Ridge/Lasso/Poly), R²/RMSE/MAE, residuals
│   ├── logistic_regression.py    # Dedicated Logistic lab: sigmoid, odds ratios, threshold tuning
│   ├── clustering.py             # K-Means (+ Elbow/Silhouette), Hierarchical (+ Dendrogram), DBSCAN
│   ├── pca.py                    # PCA Scree plot, 2D projection, loadings heatmap, recon MSE
│   └── evaluation.py             # Side-by-side multi-model benchmark leaderboard
│
├── datasets/
│   ├── loan_approval.csv         # Binary classification (mixed types + intentional missing values)
│   ├── iris.csv                  # 3-class flower classification (150 rows)
│   ├── housing_prices.csv        # Regression with numeric + categorical features (450 rows)
│   ├── mall_customers.csv        # Unsupervised customer segmentation (250 rows)
│   └── wine_features.csv         # 13-feature chemical dataset for PCA & multiclass (178 rows)
│
├── utils/
│   ├── visualization.py          # Thread-safe Matplotlib/Seaborn chart generators (PNG/base64)
│   └── helpers.py                # Safe CSV ingestion, validation, EDA profiling, JSON helpers
│
└── assets/
    ├── index.html                # Workbench UI
    ├── style.css                 # Responsive academic workbench styling
    ├── app.js                    # Interactive frontend controller
    └── demo_*.png                # Generated visual demonstrations from live runs
```

### Data-Leakage Prevention Architecture
1. **Split First (`modules/preprocessing.py`)**: `split_dataset()` splits raw `(X, y)` into `X_train, X_test, y_train, y_test` *before* computing any statistics.
2. **Pipeline Encapsulation**: `ColumnTransformer` (imputers + encoders + scalers) is placed inside `sklearn.pipeline.Pipeline([("preprocessor", ...), ("model", ...)])`.
3. **Cross-Validation Integrity**: During `StratifiedKFold` / `KFold` CV, each fold fits the preprocessor exclusively on its `k-1` training folds and transforms the held-out validation fold independently.

---

## 2. Local Setup & Running Instructions

### Prerequisites
- Python **3.10+** (tested on Python 3.11.6)

### Installation & Launch
```bash
# 1. Navigate into the project directory
cd ml-lab

# 2. (Recommended) Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the application locally
python app.py
```
Open your browser and visit **`http://127.0.0.1:5000`**.

---

## 3. Sample Datasets Included

| Dataset | Rows × Cols | Best Suited Modules | Key Teaching Point |
|---|---:|---|---|
| `loan_approval.csv` | 400 × 7 | Preprocessing, Logistic Lab, Classification, Comparison | Mixed numeric + categorical features with ~5% missing values |
| `iris.csv` | 150 × 5 | Supervised Classification, PCA, Clustering | Classic 3-class linear/non-linear separation |
| `housing_prices.csv` | 450 × 7 | Regression, Model Comparison | Continuous target prediction with residual & coefficient inspection |
| `mall_customers.csv` | 250 × 4 | Clustering (K-Means, Hierarchical, DBSCAN) | Discovering 5 distinct customer segments + Elbow/Silhouette analysis |
| `wine_features.csv` | 178 × 14 | PCA, Multiclass Classification | High-dimensional correlation compression & component loadings |

---

## 4. Implemented Algorithms & Mathematical Foundations

### A. Preprocessing (`modules/preprocessing.py`)
- **Imputation**: `SimpleImputer` with `mean`, `median`, `most_frequent`, or constant `"Missing"`.
- **Encoding**: `OneHotEncoder(handle_unknown="ignore")` for nominal categories, or `OrdinalEncoder` for compact tree representations.
- **Scaling**: `StandardScaler` ($z = \frac{x-\mu}{\sigma}$), `MinMaxScaler` ($[0,1]$), `RobustScaler` (median & IQR, outlier-resistant), or `None`.

### B. Supervised Classification (`modules/supervised.py`)
1. **K-Nearest Neighbors (KNN)**: Non-parametric instance-based learner classifying by majority vote (uniform or distance-weighted) over the $k$ closest points in scaled feature space.
2. **Decision Tree**: Recursive axis-aligned partitioning minimizing Gini impurity or Shannon entropy; controlled via `max_depth`.
3. **Random Forest**: Bootstrap-aggregated (bagged) ensemble of decorrelated decision trees reducing variance and preventing overfitting.
4. **Support Vector Machine (SVM)**: Maximum-margin hyperplane classifier with kernel trick (`rbf`, `linear`, `poly`), regularization $C$, and probability calibration.
5. **Gaussian Naive Bayes**: Probabilistic Bayes-rule classifier assuming conditionally independent Gaussian features; fast baseline.
6. **Gradient Boosting**: Sequential additive ensemble fitting shallow trees to pseudo-residuals of previous trees.

*Metrics*: Accuracy, Precision, Recall, F1-Score, ROC-AUC (binary & multiclass One-vs-Rest), Stratified K-Fold CV accuracy, Confusion Matrix, and Feature/Permutation Importance.

### C. Regression (`modules/regression.py`)
1. **Linear Regression (OLS)**: Minimizes residual sum of squares $\sum (y_i - \hat{y}_i)^2$.
2. **Ridge Regression ($L_2$)**: Adds $\alpha \|w\|_2^2$ penalty to shrink correlated coefficients and stabilize ill-conditioned matrices.
3. **Lasso Regression ($L_1$)**: Adds $\alpha \|w\|_1$ penalty, driving weak feature weights to exact zero (embedded feature selection).
4. **Polynomial Regression**: Expands features via `PolynomialFeatures(degree)` followed by regularized `Ridge` to capture non-linear curves.
5. **Decision Tree & Random Forest Regressors**: Non-linear piecewise constant / ensemble predictions.
6. **Support Vector Regressor (SVR)**: Fits a flat function within an $\varepsilon$-insensitive tube while penalizing errors beyond $\varepsilon$ via $C$.

*Metrics*: $R^2$, Adjusted $R^2$, MSE, RMSE, MAE, K-Fold CV $R^2$, Actual-vs-Predicted scatter, and Residual diagnostic plots.

### D. Logistic Regression Lab (`modules/logistic_regression.py`)
- Models log-odds $\ln\frac{P(y=1|x)}{1-P(y=1|x)} = w^T x + b$ passed through the sigmoid $\sigma(z) = \frac{1}{1+e^{-z}}$.
- Reports **Odds Ratios** ($e^{w_j}$), **Log-Loss** (cross-entropy), **ROC-AUC**, **Precision-Recall AP**, and **interactive decision threshold tuning** ($\tau \in [0.05, 0.95]$) showing the precision/recall trade-off live.

### E. Unsupervised Clustering (`modules/clustering.py`)
1. **K-Means**: Partitions points into $k$ Voronoi cells minimizing within-cluster sum of squares (inertia); includes automated **Elbow & Silhouette sweep** ($k=2..10$).
2. **Hierarchical Agglomerative**: Bottom-up merging (`ward`, `complete`, `average` linkage) visualized with a **Dendrogram**.
3. **DBSCAN**: Density-based clustering (`eps`, `min_samples`) capable of discovering arbitrary shapes and labeling sparse outliers as Noise (`-1`).

*Metrics*: Silhouette Score ($\in [-1, 1]$, higher is better), Davies-Bouldin Index (lower is better), Calinski-Harabasz Index (higher is better), and cluster profile averages.

### F. Principal Component Analysis (`modules/pca.py`)
- Orthogonal eigendecomposition of the standardized covariance matrix projecting data onto directions of maximum variance.
- Displays **Scree & Cumulative Variance Plot**, **2D PC1-vs-PC2 Scatter**, **Component Loadings Heatmap**, and **Reconstruction MSE** to quantify information loss.

---

## 5. Visual Demonstrations (Generated from Live Runs)

| Supervised ROC (`loan_approval.csv`) | Logistic Sigmoid & Threshold (`loan_approval.csv`) |
|---|---|
| ![Supervised ROC](assets/demo_supervised_roc.png) | ![Logistic Sigmoid](assets/demo_logistic_sigmoid.png) |

| Regression Fit (`housing_prices.csv`) | K-Means Clustering (`mall_customers.csv`) |
|---|---|
| ![Regression Fit](assets/demo_regression_fit.png) | ![K-Means Clusters](assets/demo_clustering_kmeans.png) |

| PCA Scree Plot (`wine_features.csv`) | Multi-Model Benchmark (`loan_approval.csv`) |
|---|---|
| ![PCA Scree](assets/demo_pca_scree.png) | ![Model Comparison](assets/demo_model_comparison.png) |

---

## 6. Academic Viva Demonstration Guide

### Recommended 8-Minute Live Demo Script
1. **Dataset & Leak-Free Preprocessing (1.5 min)**:
   - Load `loan_approval.csv` in the sidebar. Point out that it has categorical columns (`education`, `property_area`) and missing cells (`credit_score`, `employment_years`).
   - Open **Dataset & Preprocessing**, click **Preview Transformed Matrix**, and highlight that the `ColumnTransformer` was fit **only on the 320 training rows** before transforming the 80 test rows.
2. **Logistic Regression Lab & Threshold Tuning (2 min)**:
   - Open **Logistic Regression Lab**, train on `loan_status`, and inspect **Odds Ratios** (e.g., higher `credit_score` increases approval odds).
   - Drag the **Interactive Decision Threshold** slider from `0.50` to `0.70` and show how Precision rises while Recall drops in real time on the Confusion Matrix and Sigmoid curve.
3. **Supervised Classification & Benchmark (1.5 min)**:
   - Switch to **Model Comparison** and run the Classification Suite on `loan_status` to rank all 7 models by F1-score, ROC-AUC, CV accuracy, and fit latency.
   - Run **Live Single-Sample Inference** in Supervised Classification with custom applicant values.
4. **Regression Diagnostics (1 min)**:
   - Load `housing_prices.csv`, go to **Regression**, train Ridge vs. Random Forest, and explain the Residual Plot (random scatter around 0 = good model specification).
5. **Unsupervised Clustering & PCA (2 min)**:
   - Load `mall_customers.csv`, run **K-Means** (`k=5`), and justify `k=5` using the **Elbow & Silhouette** plots.
   - Load `wine_features.csv`, run **PCA** (`k=4`, colored by `cultivar`), and show how 4 components capture most of the 13-feature variance with low reconstruction MSE.

### Anticipated Viva Questions & Crisp Answers
- **Q: How did you prevent data leakage?**
  *A: `split_dataset()` performs `train_test_split` first. Imputation, one-hot encoding, and feature scaling are encapsulated inside a Scikit-learn `Pipeline`, so `.fit()` never sees `X_test` or validation folds during cross-validation.*
- **Q: Why use StandardScaler before PCA, SVM, KNN, and Logistic Regression?**
  *A: Distance-based (KNN, K-Means), margin-based (SVM), regularized linear models (Ridge/Lasso/Logistic), and variance-maximizing PCA are scale-sensitive. Without scaling, high-magnitude features like `applicant_income` (~60,000) dominate low-magnitude features like `employment_years` (~10).*
- **Q: Why is Accuracy alone insufficient for classification?**
  *A: On imbalanced classes, predicting the majority class yields high accuracy while failing minority detection. Precision, Recall, F1-score, ROC-AUC, and the Confusion Matrix expose false positives vs. false negatives.*
- **Q: What does Adjusted $R^2$ tell you that regular $R^2$ does not?**
  *A: Regular $R^2$ never decreases when adding irrelevant features, whereas Adjusted $R^2$ penalizes model complexity ($p$) relative to sample size ($n$).*
