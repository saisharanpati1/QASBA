"""
Inter-Band Redundancy and Correlation Analysis Module for QASBA.

Provides:
- Pairwise Pearson correlation matrix calculation
- Redundancy identification based on user correlation threshold
- Redundancy clusters / connected components
- Per-band redundancy score calculation (mean absolute correlation with other bands)
- Safe handling of zero-variance / constant bands (zero covariance / zero correlation)
"""

from typing import Tuple, List, Dict, Any, Set
import numpy as np


def compute_correlation_matrix(cube: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Compute pairwise Pearson correlation matrix between all spectral bands.
    
    Formula:
        r_{i, j} = Cov(B_i, B_j) / (sigma_{B_i} * sigma_{B_j})
        
    Handles constant/dead bands by assigning correlation = 0.0 (or 1.0 for self-correlation).
    
    Parameters
    ----------
    cube : np.ndarray, shape (H, W, B)
        Hyperspectral cube.
    eps : float
        Zero-variance threshold.
        
    Returns
    -------
    corr_matrix : np.ndarray, shape (B, B), values in [-1.0, 1.0]
    """
    if cube.ndim != 3:
        raise ValueError(f"Expected 3D cube (H, W, B), got shape {cube.shape}")

    h, w, b = cube.shape
    # Flatten spatial dimensions: shape (N, B) where N = H * W
    pixels = cube.reshape(-1, b).astype(np.float32)
    
    # Check band standard deviations
    stds = np.std(pixels, axis=0)
    valid_mask = (stds > eps) & (~np.isnan(stds))
    
    # Initialize correlation matrix with identity
    corr_matrix = np.eye(b, dtype=np.float32)
    
    # If some bands have variance > 0, compute their correlations
    if np.any(valid_mask):
        valid_indices = np.where(valid_mask)[0]
        valid_pixels = pixels[:, valid_indices]
        
        # Center pixels
        centered = valid_pixels - np.mean(valid_pixels, axis=0, keepdims=True)
        # Covariance numerator
        cov = np.dot(centered.T, centered) / float(pixels.shape[0])
        # Outer product of standard deviations
        denom = np.outer(stds[valid_indices], stds[valid_indices])
        denom = np.maximum(denom, eps)
        
        sub_corr = cov / denom
        sub_corr = np.clip(sub_corr, -1.0, 1.0)
        
        # Insert into full matrix
        for i_idx, bi in enumerate(valid_indices):
            for j_idx, bj in enumerate(valid_indices):
                corr_matrix[bi, bj] = sub_corr[i_idx, j_idx]
                
    # Ensure diagonal is strictly 1.0
    np.fill_diagonal(corr_matrix, 1.0)
    
    return corr_matrix


def identify_redundant_pairs(
    corr_matrix: np.ndarray,
    threshold: float = 0.90
) -> List[Dict[str, Any]]:
    """
    Find all unique pairs of bands whose absolute Pearson correlation >= threshold.
    
    Parameters
    ----------
    corr_matrix : np.ndarray, shape (B, B)
    threshold : float
        Correlation cutoff (e.g. 0.90 or 0.95).
        
    Returns
    -------
    redundant_pairs : list of dict
        List of dicts: {"band_1": i, "band_2": j, "correlation": r}
    """
    b = corr_matrix.shape[0]
    pairs = []
    
    for i in range(b):
        for j in range(i + 1, b):
            r = float(corr_matrix[i, j])
            if abs(r) >= threshold:
                pairs.append({
                    "band_1": i,
                    "band_2": j,
                    "correlation": r,
                    "abs_correlation": abs(r)
                })
                
    # Sort descending by absolute correlation
    pairs.sort(key=lambda x: x["abs_correlation"], reverse=True)
    return pairs


def find_redundancy_clusters(
    corr_matrix: np.ndarray,
    threshold: float = 0.90
) -> List[List[int]]:
    """
    Group highly correlated bands into connected redundancy clusters.
    Uses breadth-first graph traversal where an edge exists if |r_{i,j}| >= threshold.
    
    Parameters
    ----------
    corr_matrix : np.ndarray, shape (B, B)
    threshold : float
    
    Returns
    -------
    clusters : list of list of int
        List of clusters containing >= 2 correlated bands.
    """
    b = corr_matrix.shape[0]
    adj: Dict[int, Set[int]] = {i: set() for i in range(b)}
    
    for i in range(b):
        for j in range(i + 1, b):
            if abs(corr_matrix[i, j]) >= threshold:
                adj[i].add(j)
                adj[j].add(i)
                
    visited: Set[int] = set()
    clusters: List[List[int]] = []
    
    for i in range(b):
        if i not in visited and len(adj[i]) > 0:
            cluster = []
            queue = [i]
            visited.add(i)
            while queue:
                curr = queue.pop(0)
                cluster.append(curr)
                for neighbor in adj[curr]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
            if len(cluster) >= 2:
                clusters.append(sorted(cluster))
                
    return clusters


def compute_per_band_redundancy_score(corr_matrix: np.ndarray) -> List[float]:
    """
    Calculate an individual redundancy penalty score for each band, defined as
    the mean absolute correlation with all other bands (excluding self-correlation).
    
    Equation:
        Redundancy(b) = (1 / (B - 1)) * sum_{j != b} |r_{b, j}|
        
    Ranges from 0.0 (completely orthogonal/independent) to 1.0 (completely redundant).
    """
    b = corr_matrix.shape[0]
    if b <= 1:
        return [0.0]
        
    abs_corr = np.abs(corr_matrix)
    redundancy_scores = []
    
    for i in range(b):
        # Exclude diagonal element (which is 1.0)
        row_corrs = np.delete(abs_corr[i, :], i)
        redundancy_scores.append(float(np.mean(row_corrs)))
        
    return redundancy_scores
