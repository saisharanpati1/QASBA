"""
Spectral Band Extraction and Profile Analysis Module for QASBA.

Provides:
- Single and multi-band 2D image slicing
- Pixel spectral profile sampling
- Class-mean spectral signature computation
- Sub-cube extraction given selected band indices
- Standard and False-Color RGB composite synthesis based on band wavelengths or indices
"""

from typing import List, Tuple, Dict, Optional, Union
import numpy as np


def extract_band(cube: np.ndarray, band_idx: int) -> np.ndarray:
    """
    Extract a single 2D spectral band from a 3D cube.
    
    Parameters
    ----------
    cube : np.ndarray, shape (H, W, B)
        Hyperspectral cube.
    band_idx : int
        0-indexed band index.
        
    Returns
    -------
    band_2d : np.ndarray, shape (H, W)
    """
    if cube.ndim != 3:
        raise ValueError(f"Expected 3D cube, got {cube.ndim}D array")
    b = cube.shape[2]
    if not (0 <= band_idx < b):
        raise IndexError(f"Band index {band_idx} is out of bounds for cube with {b} bands (0 to {b-1})")
        
    return cube[:, :, band_idx].copy()


def extract_bands_subset(cube: np.ndarray, selected_indices: List[int]) -> np.ndarray:
    """
    Extract a sub-cube containing only the specified spectral bands.
    
    Parameters
    ----------
    cube : np.ndarray, shape (H, W, B)
        Hyperspectral cube.
    selected_indices : list of int
        Indices of bands to retain.
        
    Returns
    -------
    sub_cube : np.ndarray, shape (H, W, len(selected_indices))
    """
    if cube.ndim != 3:
        raise ValueError("Cube must be a 3D array (H, W, B)")
    if not selected_indices:
        raise ValueError("selected_indices list cannot be empty")
        
    b = cube.shape[2]
    for idx in selected_indices:
        if not (0 <= idx < b):
            raise IndexError(f"Selected index {idx} out of range [0, {b-1}]")
            
    return cube[:, :, selected_indices].copy()


def get_pixel_spectrum(cube: np.ndarray, y: int, x: int) -> np.ndarray:
    """
    Extract the complete spectral signature for a specific spatial coordinate.
    
    Parameters
    ----------
    cube : np.ndarray, shape (H, W, B)
    y : int
        Row coordinate (0 to H-1).
    x : int
        Column coordinate (0 to W-1).
        
    Returns
    -------
    spectrum : np.ndarray, shape (B,)
    """
    h, w, b = cube.shape
    if not (0 <= y < h and 0 <= x < w):
        raise IndexError(f"Coordinate ({y}, {x}) is out of image spatial bounds ({h}, {w})")
        
    return cube[y, x, :].copy()


def compute_class_mean_signatures(
    cube: np.ndarray,
    ground_truth: np.ndarray,
    ignore_background: bool = True
) -> Dict[int, np.ndarray]:
    """
    Compute mean spectral reflectance/radiance signatures for each class in ground truth.
    
    Parameters
    ----------
    cube : np.ndarray, shape (H, W, B)
    ground_truth : np.ndarray, shape (H, W)
    ignore_background : bool
        If True, ignore class label 0 (standard unclassified/background).
        
    Returns
    -------
    signatures : dict mapping class_id -> np.ndarray of shape (B,)
    """
    h, w, b = cube.shape
    if ground_truth.shape != (h, w):
        raise ValueError(f"Ground truth shape {ground_truth.shape} does not match cube spatial shape {(h, w)}")
        
    unique_classes = np.unique(ground_truth)
    signatures = {}
    
    for cls in unique_classes:
        if ignore_background and cls == 0:
            continue
        mask = (ground_truth == cls)
        if np.any(mask):
            class_pixels = cube[mask, :]  # shape (N, B)
            mean_sig = np.mean(class_pixels, axis=0)
            signatures[int(cls)] = mean_sig
            
    return signatures


def create_rgb_composite(
    cube: np.ndarray,
    wavelengths: Optional[List[float]] = None,
    red_idx: Optional[int] = None,
    green_idx: Optional[int] = None,
    blue_idx: Optional[int] = None,
    composite_type: str = "true_color",
    percentile_clip: Tuple[float, float] = (1.0, 99.0)
) -> np.ndarray:
    """
    Synthesize an 8-bit RGB composite image for visual inspection.
    
    Parameters
    ----------
    cube : np.ndarray, shape (H, W, B)
    wavelengths : list of float, optional
        Band center wavelengths in nm.
    red_idx, green_idx, blue_idx : int, optional
        Explicit band indices. If None, automatically estimated from wavelengths or default spacing.
    composite_type : str
        'true_color' : Red (~650nm), Green (~550nm), Blue (~480nm)
        'false_color_cir' : NIR (~850nm), Red (~650nm), Green (~550nm) (Color Infrared)
        'swir_nir' : SWIR (~1600nm), NIR (~850nm), Red (~650nm)
    percentile_clip : tuple of (float, float)
        Contrast stretch percentiles to avoid outlier saturation.
        
    Returns
    -------
    rgb_img : np.ndarray, shape (H, W, 3), dtype uint8
    """
    h, w, b = cube.shape
    
    # Helper to find closest band to target wavelength
    def _find_closest_band(target_nm: float) -> int:
        if wavelengths and len(wavelengths) == b:
            diffs = [abs(wl - target_nm) for wl in wavelengths]
            return int(np.argmin(diffs))
        return 0

    if red_idx is None or green_idx is None or blue_idx is None:
        if wavelengths and len(wavelengths) == b:
            if composite_type == "false_color_cir":
                r_i = _find_closest_band(850.0) # NIR
                g_i = _find_closest_band(650.0) # Red
                b_i = _find_closest_band(550.0) # Green
            elif composite_type == "swir_nir":
                r_i = _find_closest_band(1600.0) # SWIR
                g_i = _find_closest_band(850.0)  # NIR
                b_i = _find_closest_band(650.0)  # Red
            else: # true_color
                r_i = _find_closest_band(640.0) # Red
                g_i = _find_closest_band(550.0) # Green
                b_i = _find_closest_band(470.0) # Blue
        else:
            # Fallback when wavelengths not specified
            if b >= 3:
                r_i = int(b * 0.70)
                g_i = int(b * 0.40)
                b_i = int(b * 0.15)
            elif b == 2:
                r_i, g_i, b_i = 1, 0, 0
            else:
                r_i, g_i, b_i = 0, 0, 0
    else:
        r_i, g_i, b_i = red_idx, green_idx, blue_idx

    # Clamp indices safely
    r_i = max(0, min(r_i, b - 1))
    g_i = max(0, min(g_i, b - 1))
    b_i = max(0, min(b_i, b - 1))

    r_band = cube[:, :, r_i].astype(np.float32)
    g_band = cube[:, :, g_i].astype(np.float32)
    b_band = cube[:, :, b_i].astype(np.float32)

    rgb = np.stack([r_band, g_band, b_band], axis=2)

    # Robust percentile-based dynamic range contrast stretching
    rgb_stretched = np.zeros_like(rgb, dtype=np.uint8)
    p_low, p_high = percentile_clip
    
    for c in range(3):
        channel = rgb[:, :, c]
        vmin = np.nanpercentile(channel, p_low)
        vmax = np.nanpercentile(channel, p_high)
        if vmax > vmin:
            scaled = np.clip((channel - vmin) / (vmax - vmin), 0.0, 1.0)
            rgb_stretched[:, :, c] = (scaled * 255.0).astype(np.uint8)
        else:
            rgb_stretched[:, :, c] = 0

    return rgb_stretched
