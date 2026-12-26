"""
Spectral Band Quality Metrics Module for QASBA.

Computes:
1. Shannon Entropy (Information content in bits)
2. Spatial Variance (Contrast / Dispersion)
3. Spatial Gradient Energy / Edge Density (Structural high-frequency detail)
4. Effective Dynamic Range (99th percentile - 1st percentile)
5. Comprehensive per-band metric extraction

Includes rigorous academic documentation of metric limitations:
- High entropy or variance DOES NOT inherently guarantee high-quality information;
  additive high-frequency noise inflates both entropy and variance!
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from scipy.ndimage import sobel


def calculate_entropy(band: np.ndarray, bins: int = 256, eps: float = 1e-12) -> float:
    """
    Calculate Shannon Entropy of a spectral band in bits.
    
    Equation:
        H(X) = - sum_{i=1}^K p(x_i) * log2(p(x_i))
        
    Limitations:
        Additive stochastic noise increases disorder, driving entropy higher.
        Therefore, high entropy alone does NOT signify high signal quality;
        it must be evaluated concurrently with noise and SNR estimates.
        
    Parameters
    ----------
    band : np.ndarray, shape (H, W)
    bins : int
        Number of histogram bins (default 256).
    eps : float
        Numerical floor for p(x) to prevent log2(0).
        
    Returns
    -------
    entropy : float (in bits)
    """
    if band.ndim != 2:
        raise ValueError("Band must be 2D")

    # If band is constant or has zero variance, entropy is 0.0 bits
    b_min = float(np.min(band))
    b_max = float(np.max(band))
    if abs(b_max - b_min) < 1e-9:
        return 0.0

    counts, _ = np.histogram(band.ravel(), bins=bins, range=(b_min, b_max))
    total_pixels = band.size
    probabilities = counts[counts > 0] / total_pixels
    
    # Shannon Entropy formula
    entropy = -np.sum(probabilities * np.log2(probabilities + eps))
    return float(max(0.0, entropy))


def calculate_variance(band: np.ndarray, eps: float = 1e-12) -> float:
    """
    Calculate spatial variance of a spectral band:
        Var(X) = (1/N) * sum_{i=1}^N (x_i - mu)^2
        
    Limitations:
        Noise adds directly to variance (Var_total = Var_signal + Var_noise).
        A corrupted band with high noise power will exhibit artificially elevated variance.
    """
    if band.ndim != 2:
        raise ValueError("Band must be 2D")
    v = float(np.var(band))
    return 0.0 if v < eps or np.isnan(v) else v


def calculate_gradient_energy(band: np.ndarray) -> float:
    """
    Calculate spatial gradient energy (Sobel edge magnitude) of the band:
        E_grad = (1/N) * sum (dx^2 + dy^2)
        
    Measures the prevalence of crisp spatial edges and textures.
    """
    if band.ndim != 2:
        raise ValueError("Band must be 2D")
        
    b_min = float(np.min(band))
    b_max = float(np.max(band))
    if abs(b_max - b_min) < 1e-9:
        return 0.0
        
    # Normalize to [0, 1] for scale-invariant gradient energy
    norm_band = (band - b_min) / (b_max - b_min)
    
    dx = sobel(norm_band, axis=1) / 4.0
    dy = sobel(norm_band, axis=0) / 4.0
    grad_mag_sq = dx ** 2 + dy ** 2
    return float(np.mean(grad_mag_sq))


def calculate_dynamic_range(band: np.ndarray, percentiles: Tuple[float, float] = (1.0, 99.0)) -> float:
    """
    Calculate effective dynamic range using robust percentiles to reject extreme outliers.
    """
    if band.ndim != 2:
        raise ValueError("Band must be 2D")
    p_low, p_high = percentiles
    v_low = float(np.percentile(band, p_low))
    v_high = float(np.percentile(band, p_high))
    return float(max(0.0, v_high - v_low))


def compute_cube_quality_metrics(cube: np.ndarray) -> Dict[str, Any]:
    """
    Extract comprehensive quality metrics across all spectral bands in a cube.
    
    Parameters
    ----------
    cube : np.ndarray, shape (H, W, B)
    
    Returns
    -------
    metrics : dict
        - entropies: List[float] per-band Shannon entropy in bits
        - variances: List[float] per-band spatial variance
        - means: List[float] per-band spatial mean
        - gradient_energies: List[float] per-band Sobel gradient energy
        - dynamic_ranges: List[float] per-band effective dynamic range
        - min_values: List[float] per-band minimum
        - max_values: List[float] per-band maximum
    """
    if cube.ndim != 3:
        raise ValueError(f"Expected 3D cube (H, W, B), got shape {cube.shape}")

    b = cube.shape[2]
    entropies: List[float] = []
    variances: List[float] = []
    means: List[float] = []
    gradient_energies: List[float] = []
    dynamic_ranges: List[float] = []
    min_vals: List[float] = []
    max_vals: List[float] = []
    
    for band_idx in range(b):
        band = cube[:, :, band_idx]
        entropies.append(calculate_entropy(band))
        variances.append(calculate_variance(band))
        means.append(float(np.mean(band)))
        gradient_energies.append(calculate_gradient_energy(band))
        dynamic_ranges.append(calculate_dynamic_range(band))
        min_vals.append(float(np.min(band)))
        max_vals.append(float(np.max(band)))
        
    return {
        "entropies": entropies,
        "variances": variances,
        "means": means,
        "gradient_energies": gradient_energies,
        "dynamic_ranges": dynamic_ranges,
        "min_values": min_vals,
        "max_values": max_vals
    }
