"""
Signal-to-Noise Ratio (SNR) Estimation Module for QASBA.

Distinguishes between:
1. Reference-Free Estimated SNR (Blind estimation for real-world hyperspectral scenes)
   - Variance-based SNR: 10 * log10( max(sigma_obs^2 - sigma_noise^2, eps) / sigma_noise^2 )
   - Mean-to-Noise Ratio (MNR): 20 * log10( mu_band / sigma_noise )
2. Reference-Based SNR (Ground-truth reference available, e.g. synthetic data)
   - 10 * log10( sum(I_ref^2) / sum((I - I_ref)^2) )

Includes safe finite boundary clipping to avoid numerical singularities (-inf / +inf).
"""

from typing import List, Dict, Any, Optional, Union
import numpy as np
from src.noise_estimation import estimate_noise_laplacian_mad, estimate_cube_noise


def calculate_reference_snr(band: np.ndarray, reference_band: np.ndarray, eps: float = 1e-10) -> float:
    """
    Calculate Reference-Based SNR (in decibels, dB) when the pristine uncorrupted
    reference band is explicitly available.
    
    Formula:
        SNR_ref = 10 * log10( sum(I_ref^2) / (sum((I - I_ref)^2) + eps) )
        
    Parameters
    ----------
    band : np.ndarray, shape (H, W)
        Corrupted/observed spectral band.
    reference_band : np.ndarray, shape (H, W)
        True uncorrupted reference band.
    eps : float
        Numerical stability epsilon.
        
    Returns
    -------
    snr_db : float
        SNR in decibels (dB), safely clipped to [-10.0, 80.0] dB.
    """
    if band.shape != reference_band.shape:
        raise ValueError(f"Shape mismatch: band {band.shape} vs ref {reference_band.shape}")
        
    signal_power = float(np.sum(reference_band.astype(np.float64) ** 2))
    noise_power = float(np.sum((band.astype(np.float64) - reference_band.astype(np.float64)) ** 2))
    
    if signal_power <= eps:
        return 0.0
    if noise_power <= eps:
        return 80.0  # Perfect lossless reconstruction ceiling
        
    snr_linear = signal_power / noise_power
    snr_db = 10.0 * np.log10(snr_linear)
    return float(np.clip(snr_db, -10.0, 80.0))


def estimate_band_snr(
    band: np.ndarray,
    noise_std: Optional[float] = None,
    method: str = "variance_based",
    eps: float = 1e-8
) -> float:
    """
    Blind (reference-free) SNR estimation for a single spectral band.
    
    Methods:
    - 'variance_based':
        sigma_obs^2 = Var(band)
        sigma_signal^2 = max(sigma_obs^2 - sigma_noise^2, eps)
        SNR_dB = 10 * log10( sigma_signal^2 / (sigma_noise^2 + eps) )
        
    - 'mean_to_noise' (MNR):
        SNR_dB = 20 * log10( max(mean(band), eps) / (sigma_noise + eps) )
        
    Parameters
    ----------
    band : np.ndarray, shape (H, W)
    noise_std : float, optional
        Precomputed noise standard deviation. If None, estimated via Immerkaer Laplacian MAD.
    method : str
        'variance_based' or 'mean_to_noise'.
    eps : float
        Safety epsilon.
        
    Returns
    -------
    snr_db : float
        Estimated SNR in dB, clipped to [-10.0, 60.0] dB.
    """
    if band.ndim != 2:
        raise ValueError("Band must be 2D")
        
    band_var = float(np.var(band))
    band_mean = float(np.mean(band))
    
    # Handle dead or constant band
    if band_var <= eps or np.isnan(band_var):
        return -10.0

    if noise_std is None:
        noise_std = estimate_noise_laplacian_mad(band, eps=eps)
        
    noise_var = noise_std ** 2
    
    # If noise is practically zero, SNR is high
    if noise_std <= eps:
        return 60.0

    if method == "mean_to_noise":
        if band_mean <= eps:
            return -10.0
        snr_linear = band_mean / (noise_std + eps)
        snr_db = 20.0 * np.log10(max(snr_linear, 1e-5))
    else: # variance_based
        signal_var = max(band_var - noise_var, eps * band_var)
        snr_linear = signal_var / (noise_var + eps)
        snr_db = 10.0 * np.log10(max(snr_linear, 1e-5))
        
    return float(np.clip(snr_db, -10.0, 60.0))


def estimate_cube_snr(
    cube: np.ndarray,
    noise_stds: Optional[List[float]] = None,
    method: str = "variance_based",
    eps: float = 1e-8
) -> Dict[str, Any]:
    """
    Compute reference-free estimated SNR across all spectral bands in a cube.
    
    Parameters
    ----------
    cube : np.ndarray, shape (H, W, B)
    noise_stds : list of float, optional
        Precomputed noise standard deviation per band.
    method : str
        'variance_based' or 'mean_to_noise'.
    eps : float
        Epsilon for numerical safety.
        
    Returns
    -------
    result : dict
        - snr_db_per_band: List[float] per-band SNR in decibels
        - mean_snr_db: float
        - max_snr_band: int (index of highest SNR band)
        - min_snr_band: int (index of lowest SNR band)
        - is_reference_based: bool (False)
        - formula_description: str
    """
    if cube.ndim != 3:
        raise ValueError(f"Expected 3D cube (H, W, B), got shape {cube.shape}")

    b = cube.shape[2]
    if noise_stds is None:
        noise_res = estimate_cube_noise(cube, method="laplacian_mad", eps=eps)
        noise_stds = noise_res["noise_stds"]
        
    snrs: List[float] = []
    for band_idx in range(b):
        band = cube[:, :, band_idx]
        n_std = noise_stds[band_idx] if band_idx < len(noise_stds) else None
        snr_val = estimate_band_snr(band, noise_std=n_std, method=method, eps=eps)
        snrs.append(snr_val)
        
    mean_snr = float(np.mean(snrs)) if snrs else 0.0
    max_idx = int(np.argmax(snrs)) if snrs else 0
    min_idx = int(np.argmin(snrs)) if snrs else 0
    
    formula_desc = (
        "Estimated SNR (dB) = 10 * log10(max(Var_obs - sigma_noise^2, eps) / sigma_noise^2)"
        if method == "variance_based"
        else "MNR (dB) = 20 * log10(mu_band / sigma_noise)"
    )
    
    return {
        "snr_db_per_band": snrs,
        "mean_snr_db": mean_snr,
        "max_snr_band": max_idx,
        "min_snr_band": min_idx,
        "is_reference_based": False,
        "method": method,
        "formula_description": formula_desc
    }
