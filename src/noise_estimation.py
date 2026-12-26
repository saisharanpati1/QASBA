"""
Robust Noise Estimation Module for Hyperspectral Spectral Bands.

Implements reference-free, robust spatial noise estimators:
1. Laplacian Residual Filter (Immerkaer / Donoho MAD estimator)
2. Local Spatial Differences (First-order horizontal/vertical gradients)
3. Homogeneous Patch Variance Estimator (Lowest-percentile local window variance)

Handles constant, dead, saturated, and near-zero-variance bands safely.
"""

from typing import Tuple, List, Dict, Any, Optional
import numpy as np
from scipy.signal import convolve2d


# Immerkaer 3x3 high-pass Laplacian-based noise estimation kernel
# Reference: J. Immerkaer, "Fast Noise Variance Estimation", Computer Vision and Image Understanding, 1996.
IMMERKAER_KERNEL = np.array([
    [ 1.0, -2.0,  1.0],
    [-2.0,  4.0, -2.0],
    [ 1.0, -2.0,  1.0]
], dtype=np.float32)

# Kernel norm factor: sqrt(sum(M_ij^2)) = sqrt(1+4+1+4+16+4+1+4+1) = sqrt(36) = 6.0
KERNEL_NORM = 6.0


def estimate_noise_laplacian_mad(band: np.ndarray, eps: float = 1e-8) -> float:
    """
    Estimate standard deviation of noise in a 2D spectral band using
    Immerkaer's Laplacian residual filter with Median Absolute Deviation (MAD).
    
    The filter suppresses low-frequency spatial structure (edges, smooth gradients)
    and isolates high-frequency stochastic noise. MAD provides robust scale estimation
    unaffected by sharp image boundaries or outlier edges.
    
    Equation:
        R = I * M
        sigma_n = median(|R - median(R)|) / (0.6745 * 6.0)
        
    Parameters
    ----------
    band : np.ndarray, shape (H, W)
        2D single spectral band.
    eps : float
        Small safety epsilon for near-constant bands.
        
    Returns
    -------
    noise_std : float
        Estimated additive Gaussian noise standard deviation.
    """
    if band.ndim != 2:
        raise ValueError(f"Expected 2D band, got {band.ndim}D array")

    h, w = band.shape
    if h < 3 or w < 3:
        # Band too small for 3x3 kernel
        return float(np.std(band))

    # Fast safety check for constant or zero-variance bands
    band_var = float(np.var(band))
    if band_var <= eps or np.isnan(band_var):
        return 0.0

    # Convolve with Immerkaer high-pass filter (valid region only to avoid boundary artifacts)
    residual = convolve2d(band.astype(np.float32), IMMERKAER_KERNEL, mode="valid")
    
    if residual.size == 0:
        return 0.0
        
    # Robust scale estimator: Median Absolute Deviation (MAD)
    med = np.median(residual)
    mad = np.median(np.abs(residual - med))
    
    # Normal consistency factor 0.6745 * kernel norm factor 6.0 = 4.047
    noise_std = float(mad / (0.6745 * KERNEL_NORM))
    
    return max(0.0, noise_std)


def estimate_noise_local_diff(band: np.ndarray, eps: float = 1e-8) -> float:
    """
    Estimate noise standard deviation using first-order spatial differences:
        delta_x = I(y, x+1) - I(y, x)
        delta_y = I(y+1, x) - I(y, x)
        sigma_n = median(|delta|) / (0.6745 * sqrt(2))
    
    Parameters
    ----------
    band : np.ndarray, shape (H, W)
    eps : float
        Safety threshold.
        
    Returns
    -------
    noise_std : float
    """
    if band.ndim != 2:
        raise ValueError("Band must be 2D")
        
    h, w = band.shape
    if h < 2 or w < 2:
        return 0.0
        
    band_var = float(np.var(band))
    if band_var <= eps or np.isnan(band_var):
        return 0.0

    diff_x = np.diff(band, axis=1)
    diff_y = np.diff(band, axis=0)
    
    combined = np.concatenate([diff_x.ravel(), diff_y.ravel()])
    med = np.median(combined)
    mad = np.median(np.abs(combined - med))
    
    noise_std = float(mad / (0.6745 * np.sqrt(2.0)))
    return max(0.0, noise_std)


def estimate_noise_homogeneous_patches(
    band: np.ndarray,
    patch_size: int = 7,
    percentile: float = 15.0,
    eps: float = 1e-8
) -> float:
    """
    Estimate noise from homogeneous spatial patches.
    Divides the band into non-overlapping patches, computes variance in each patch,
    and takes a low percentile (default 15th) where scene texture is minimal.
    
    Parameters
    ----------
    band : np.ndarray, shape (H, W)
    patch_size : int
        Size of square patch (default 7x7).
    percentile : float
        Percentile of patch variances to consider as homogeneous noise floor.
    eps : float
        Safety threshold.
        
    Returns
    -------
    noise_std : float
    """
    h, w = band.shape
    if h < patch_size or w < patch_size:
        return estimate_noise_laplacian_mad(band, eps=eps)

    band_var = float(np.var(band))
    if band_var <= eps or np.isnan(band_var):
        return 0.0

    n_rows = h // patch_size
    n_cols = w // patch_size
    variances = []
    
    for r in range(n_rows):
        r_start = r * patch_size
        r_end = r_start + patch_size
        for c in range(n_cols):
            c_start = c * patch_size
            c_end = c_start + patch_size
            patch = band[r_start:r_end, c_start:c_end]
            p_var = np.var(patch)
            if not np.isnan(p_var):
                variances.append(p_var)
                
    if not variances:
        return 0.0
        
    low_var = float(np.percentile(variances, percentile))
    return float(np.sqrt(max(0.0, low_var)))


def estimate_cube_noise(
    cube: np.ndarray,
    method: str = "laplacian_mad",
    eps: float = 1e-8
) -> Dict[str, Any]:
    """
    Compute per-band noise standard deviation and variance across all bands in a cube.
    
    Parameters
    ----------
    cube : np.ndarray, shape (H, W, B)
    method : str
        'laplacian_mad' : Immerkaer Laplacian residual filter with MAD (default, recommended).
        'local_diff'    : Adjacent pixel differences with MAD.
        'homogeneous'   : 15th percentile homogeneous patch variance.
    eps : float
        Zero-variance threshold.
        
    Returns
    -------
    result : dict
        - noise_stds: List[float] per-band noise standard deviations
        - noise_variances: List[float] per-band noise variances (sigma_n^2)
        - mean_noise_std: float
        - max_noise_band: int (index of most noisy band)
        - min_noise_band: int (index of cleanest band)
        - estimator_used: str
    """
    if cube.ndim != 3:
        raise ValueError(f"Expected 3D cube (H, W, B), got shape {cube.shape}")
        
    b = cube.shape[2]
    noise_stds: List[float] = []
    
    for band_idx in range(b):
        band = cube[:, :, band_idx]
        if method == "local_diff":
            n_std = estimate_noise_local_diff(band, eps=eps)
        elif method == "homogeneous":
            n_std = estimate_noise_homogeneous_patches(band, eps=eps)
        else: # laplacian_mad
            n_std = estimate_noise_laplacian_mad(band, eps=eps)
            
        noise_stds.append(float(n_std))
        
    noise_vars = [float(s ** 2) for s in noise_stds]
    
    # Avoid zero division when all bands are dead
    mean_std = float(np.mean(noise_stds)) if noise_stds else 0.0
    max_idx = int(np.argmax(noise_stds)) if noise_stds else 0
    min_idx = int(np.argmin(noise_stds)) if noise_stds else 0
    
    return {
        "noise_stds": noise_stds,
        "noise_variances": noise_vars,
        "mean_noise_std": mean_std,
        "max_noise_band": max_idx,
        "min_noise_band": min_idx,
        "estimator_used": method
    }
