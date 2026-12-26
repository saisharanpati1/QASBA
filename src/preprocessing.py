"""
Preprocessing and Cleaning Module for Hyperspectral Data.

Provides:
- Robust NaN and Infinite value detection and imputation
- Constant and near-constant band detection
- Adaptive normalization (Min-Max, Standard, Robust, or None)
- Spatial cropping / Region of Interest (ROI) extraction
- Memory-efficient array processing
"""

from typing import Tuple, Dict, Any, Optional, List
import logging
import numpy as np

logger = logging.getLogger("QASBA.Preprocessing")


def clean_cube(
    cube: np.ndarray,
    replace_nan: bool = True,
    fill_value: Optional[float] = None
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Detect and safely clean non-finite values (NaN, +Inf, -Inf).
    
    Parameters
    ----------
    cube : np.ndarray, shape (H, W, B)
        Input hyperspectral cube.
    replace_nan : bool
        If True, replace non-finite values with band-wise median or fill_value.
    fill_value : float, optional
        Explicit fill value. If None, uses band median.
        
    Returns
    -------
    cleaned_cube : np.ndarray
        Cleaned cube with float32 precision.
    stats : dict
        Count of replaced non-finite elements and affected bands.
    """
    if cube.ndim != 3:
        raise ValueError(f"Expected 3D cube (H, W, B), got shape {cube.shape}")

    cube_clean = cube.astype(np.float32, copy=True)
    nan_mask = np.isnan(cube_clean)
    inf_mask = np.isinf(cube_clean)
    invalid_mask = nan_mask | inf_mask
    
    total_invalid = int(np.count_nonzero(invalid_mask))
    affected_bands = []
    
    if total_invalid > 0 and replace_nan:
        logger.warning(f"Detected {total_invalid} non-finite values in hyperspectral cube. Imputing...")
        h, w, b = cube_clean.shape
        for band_idx in range(b):
            band_data = cube_clean[:, :, band_idx]
            band_invalid = invalid_mask[:, :, band_idx]
            if np.any(band_invalid):
                affected_bands.append(band_idx)
                valid_vals = band_data[~band_invalid]
                if valid_vals.size > 0:
                    replacement = float(np.median(valid_vals)) if fill_value is None else fill_value
                else:
                    replacement = 0.0
                band_data[band_invalid] = replacement
                cube_clean[:, :, band_idx] = band_data
                
    stats = {
        "nan_count": int(np.count_nonzero(nan_mask)),
        "inf_count": int(np.count_nonzero(inf_mask)),
        "total_invalid": total_invalid,
        "affected_bands": affected_bands
    }
    return cube_clean, stats


def detect_constant_bands(cube: np.ndarray, eps: float = 1e-7) -> List[int]:
    """
    Identify bands that are dead, unilluminated, or constant (variance <= eps).
    
    Parameters
    ----------
    cube : np.ndarray, shape (H, W, B)
        Input hyperspectral cube.
    eps : float
        Variance threshold below which a band is flagged as constant.
        
    Returns
    -------
    constant_bands : list of int
        0-indexed indices of constant/dead bands.
    """
    if cube.ndim != 3:
        raise ValueError("Cube must have 3 dimensions (H, W, B)")
        
    b = cube.shape[2]
    constant_bands = []
    for band_idx in range(b):
        band = cube[:, :, band_idx]
        band_var = float(np.var(band))
        if np.isnan(band_var) or band_var <= eps:
            constant_bands.append(band_idx)
            
    return constant_bands


def normalize_cube(
    cube: np.ndarray,
    method: str = "minmax",
    feature_range: Tuple[float, float] = (0.0, 1.0)
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Normalize spectral values across the entire cube or per band.
    
    Parameters
    ----------
    cube : np.ndarray, shape (H, W, B)
        Input cube.
    method : str
        'minmax' : Scale global cube min-max to feature_range.
        'per_band_minmax' : Scale each individual spectral band to feature_range.
        'standard' : Zero-mean, unit-variance standardization.
        'none' : Return unmodified copy.
    feature_range : tuple of (float, float)
        Target range for min-max scaling (default 0 to 1).
        
    Returns
    -------
    norm_cube : np.ndarray
        Normalized cube.
    norm_info : dict
        Transformation parameters for invertibility or documentation.
    """
    cube_float = cube.astype(np.float32, copy=True)
    method_lower = method.lower()
    
    if method_lower == "none":
        return cube_float, {"method": "none"}
        
    elif method_lower == "minmax":
        g_min = float(np.nanmin(cube_float))
        g_max = float(np.nanmax(cube_float))
        denom = g_max - g_min
        if denom < 1e-12:
            logger.warning("Cube dynamic range is virtually zero; returning zeros.")
            return np.zeros_like(cube_float), {"method": "minmax", "min": g_min, "max": g_max}
            
        target_min, target_max = feature_range
        scaled = (cube_float - g_min) / denom
        scaled = scaled * (target_max - target_min) + target_min
        return scaled, {"method": "minmax", "min": g_min, "max": g_max, "range": feature_range}
        
    elif method_lower == "per_band_minmax":
        h, w, b = cube_float.shape
        scaled = np.zeros_like(cube_float)
        band_ranges = []
        target_min, target_max = feature_range
        for i in range(b):
            b_min = float(np.nanmin(cube_float[:, :, i]))
            b_max = float(np.nanmax(cube_float[:, :, i]))
            denom = b_max - b_min
            if denom > 1e-12:
                scaled[:, :, i] = ((cube_float[:, :, i] - b_min) / denom) * (target_max - target_min) + target_min
            else:
                scaled[:, :, i] = target_min
            band_ranges.append((b_min, b_max))
        return scaled, {"method": "per_band_minmax", "band_ranges": band_ranges}
        
    elif method_lower == "standard":
        mean = float(np.nanmean(cube_float))
        std = float(np.nanstd(cube_float))
        if std < 1e-12:
            return np.zeros_like(cube_float), {"method": "standard", "mean": mean, "std": std}
        standardized = (cube_float - mean) / std
        return standardized, {"method": "standard", "mean": mean, "std": std}
        
    else:
        raise ValueError(f"Unknown normalization method: {method}. Choose from 'minmax', 'per_band_minmax', 'standard', 'none'.")


def crop_spatial_roi(
    cube: np.ndarray,
    ground_truth: Optional[np.ndarray] = None,
    roi: Optional[Tuple[int, int, int, int]] = None
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Extract a spatial sub-region (Region of Interest) from the cube and ground truth.
    
    Parameters
    ----------
    cube : np.ndarray, shape (H, W, B)
        Hyperspectral cube.
    ground_truth : np.ndarray, optional, shape (H, W)
        Ground-truth class map.
    roi : tuple of (row_start, row_end, col_start, col_end), optional
        ROI bounding box.
        
    Returns
    -------
    cropped_cube : np.ndarray
    cropped_gt : np.ndarray or None
    """
    if roi is None:
        return cube, ground_truth
        
    r_start, r_end, c_start, c_end = roi
    h, w, _ = cube.shape
    r_start = max(0, min(r_start, h - 1))
    r_end = max(r_start + 1, min(r_end, h))
    c_start = max(0, min(c_start, w - 1))
    c_end = max(c_start + 1, min(c_end, w))
    
    cropped_cube = cube[r_start:r_end, c_start:c_end, :]
    cropped_gt = ground_truth[r_start:r_end, c_start:c_end] if ground_truth is not None else None
    
    return cropped_cube, cropped_gt
