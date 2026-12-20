"""
Linear Algebra & Matrix Decompositions
- Covariance & Correlation Matrix Analysis
- Singular Value Decomposition (SVD) & Principal Component Analysis (PCA)
- Matrix Decompositions (LU, QR, SVD)
- Ordinary Least Squares (OLS) closed-form solution: w = (X^T X)^(-1) X^T y
- Vector and Matrix Norms (L1, L2, Frobenius)
"""

import numpy as np
import pandas as pd
from scipy import linalg

def compute_covariance_correlation(df, features=None):
    """Computes Covariance matrix, Correlation matrix, and Eigen-decomposition."""
    if features is None:
        features = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3']
    
    clean_data = df[features].dropna()
    X = clean_data.values
    
    # Center the matrix
    X_centered = X - np.mean(X, axis=0)
    
    # Covariance Matrix: (X_centered.T @ X_centered) / (N - 1)
    cov_matrix = np.cov(X, rowvar=False)
    corr_matrix = np.corrcoef(X, rowvar=False)
    
    # Eigenvalues and Eigenvectors of Covariance matrix
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    # Sort in descending order
    idx = np.argsort(eigenvalues)[::-1]
    sorted_eigenvalues = eigenvalues[idx]
    sorted_eigenvectors = eigenvectors[:, idx]
    
    return {
        "features": features,
        "cov_matrix": pd.DataFrame(cov_matrix, index=features, columns=features),
        "corr_matrix": pd.DataFrame(corr_matrix, index=features, columns=features),
        "eigenvalues": sorted_eigenvalues,
        "eigenvectors": sorted_eigenvectors,
        "variance_explained_ratio": sorted_eigenvalues / np.sum(sorted_eigenvalues)
    }

def perform_svd_decomposition(df, features=None):
    """
    Performs Singular Value Decomposition: X = U * S * V^T
    Returns orthogonal components U, singular values S, and V^T, along with Frobenius norm.
    """
    if features is None:
        features = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3']
    
    clean_data = df[features].dropna()
    X = clean_data.values
    # Standardize
    X_std = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-8)
    
    U, s, Vt = np.linalg.svd(X_std, full_matrices=False)
    frobenius_norm = np.linalg.norm(s)
    
    # Reconstruct with top 2 components (dimensionality reduction)
    X_reduced = U[:, :2] @ np.diag(s[:2])
    
    return {
        "singular_values": s,
        "frobenius_norm": round(float(frobenius_norm), 4),
        "Vt_components": pd.DataFrame(Vt[:2, :], index=['PC1', 'PC2'], columns=features),
        "reduced_2d_sample": X_reduced[:100]
    }

def perform_qr_lu_decompositions(matrix_3x3):
    """
    Computes LU and QR decompositions on a 3x3 sample covariance block.
    """
    P, L, U = linalg.lu(matrix_3x3)
    Q, R = linalg.qr(matrix_3x3)
    return {
        "L": L,
        "U": U,
        "Q": Q,
        "R": R
    }

def closed_form_least_squares(X, y):
    """
    Normal Equation for Linear Regression:
    w = (X^T X)^(-1) X^T y
    """
    # Add intercept column (column of 1s)
    X_design = np.c_[np.ones(X.shape[0]), X]
    # w = inv(X^T X) X^T y
    w = np.linalg.pinv(X_design.T @ X_design) @ (X_design.T @ y)
    intercept = w[0]
    slopes = w[1:]
    
    y_pred = X_design @ w
    residuals = y - y_pred
    rss = np.sum(residuals ** 2)
    tss = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - (rss / tss)
    
    return {
        "intercept": round(float(intercept), 4),
        "slopes": [round(float(s), 4) for s in slopes],
        "r2_score": round(float(r2), 4),
        "rmse": round(float(np.sqrt(np.mean(residuals ** 2))), 4)
    }

if __name__ == "__main__":
    from etl_pipeline import query_warehouse
    df = query_warehouse("SELECT * FROM city_air_quality WHERE City='Ahmedabad'")
    cov_res = compute_covariance_correlation(df)
    print("Variance explained by top PCs:", cov_res['variance_explained_ratio'])
    svd_res = perform_svd_decomposition(df)
    print("Singular values:", svd_res['singular_values'])
