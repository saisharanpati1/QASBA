"""
Synthetic Hyperspectral Data Generator for QASBA.

Provides physics-inspired synthetic hyperspectral cubes with known endmembers,
ground-truth class maps, calibrated noise levels, and atmospheric water-absorption
bands. Useful for reproducible testing, benchmarking, and unit test suites.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np


def generate_endmember_signatures(bands: int, wavelengths: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Generate simplified physical reflectance signatures for representative land-cover classes
    across the VNIR to SWIR range (typically 400 nm to 2400 nm).
    
    Classes:
    - Vegetation: Green peak ~550nm, red absorption ~680nm, sharp red edge ~700-750nm, NIR plateau.
    - Water: High reflectance in blue-green, virtually zero reflectance in NIR/SWIR.
    - Soil: Steady monotonic increase from VNIR to SWIR.
    - Built-up/Concrete: Moderate, relatively flat reflectance with slight rise.
    - Mineral: Distinct absorption troughs (e.g., clay/carbonate features in SWIR ~2200nm).
    """
    w = wavelengths
    
    # Vegetation
    veg = np.zeros(bands, dtype=np.float32)
    for i, wl in enumerate(w):
        if wl < 500:
            veg[i] = 0.05 + 0.02 * (wl - 400) / 100.0
        elif wl < 550:
            veg[i] = 0.07 + 0.08 * (wl - 500) / 50.0  # Green peak
        elif wl < 670:
            veg[i] = 0.15 - 0.10 * (wl - 550) / 120.0 # Red absorption
        elif wl < 760:
            veg[i] = 0.05 + 0.45 * (wl - 670) / 90.0  # Red edge
        elif wl < 1300:
            veg[i] = 0.50 + 0.05 * np.sin((wl - 760) / 100.0) # NIR plateau
        else:
            veg[i] = 0.35 - 0.15 * ((wl - 1300) / 1100.0) # SWIR decline
            
    # Water
    water = 0.15 * np.exp(-0.003 * (w - 400))
    water[w > 800] = 0.01  # Strong NIR absorption
    
    # Soil
    soil = 0.10 + 0.45 * (1.0 - np.exp(-0.0015 * (w - 400)))
    
    # Built-up / Concrete
    concrete = 0.25 + 0.10 * np.sin((w - 400) / 500.0)
    
    # Mineral (Clay-like)
    mineral = 0.20 + 0.30 * ((w - 400) / 2000.0)
    # Carbonate / Al-OH absorption feature around 2200 nm
    swir_trough = np.exp(-((w - 2200.0) / 40.0) ** 2)
    mineral -= 0.15 * swir_trough
    
    return {
        "Vegetation": np.clip(veg, 0.01, 1.0),
        "Water": np.clip(water, 0.005, 1.0),
        "Soil": np.clip(soil, 0.01, 1.0),
        "Built-up": np.clip(concrete, 0.01, 1.0),
        "Mineral": np.clip(mineral, 0.01, 1.0)
    }


def generate_synthetic_cube(
    height: int = 64,
    width: int = 64,
    bands: int = 60,
    seed: int = 42,
    noise_level: float = 0.02,
    inject_bad_bands: bool = True
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Generate a complete synthetic hyperspectral data cube with ground truth.
    
    Parameters
    ----------
    height : int
        Spatial height in pixels.
    width : int
        Spatial width in pixels.
    bands : int
        Number of spectral bands (default 60 bands from 400 to 2400 nm).
    seed : int
        Random seed for reproducibility.
    noise_level : float
        Baseline Gaussian noise standard deviation.
    inject_bad_bands : bool
        If True, inject atmospheric water absorption noise (bands around 1400 & 1900 nm),
        one dead/constant band, and one extreme noisy striping band.
        
    Returns
    -------
    cube : np.ndarray, shape (height, width, bands), float32
        The synthetic hyperspectral cube (reflectance/radiance values).
    ground_truth : np.ndarray, shape (height, width), int32
        Per-pixel class indices (1 to 5; 0 = background/unlabeled).
    metadata : dict
        Dataset provenance, band wavelengths, class labels, and known bad band indices.
    """
    rng = np.random.default_rng(seed)
    
    # 1. Define Spectral Wavelengths (400 nm to 2400 nm)
    wavelengths = np.linspace(400.0, 2400.0, bands, dtype=np.float32)
    
    # 2. Endmember Spectral Library
    signatures = generate_endmember_signatures(bands, wavelengths)
    class_names = ["Background", "Vegetation", "Water", "Soil", "Built-up", "Mineral"]
    endmember_keys = ["Vegetation", "Water", "Soil", "Built-up", "Mineral"]
    
    # 3. Create Spatial Ground Truth Map (5 distinct spatial regions + transitions)
    ground_truth = np.zeros((height, width), dtype=np.int32)
    
    # Segmented spatial zones
    y, x = np.ogrid[:height, :width]
    
    # Zone 1: Vegetation (North-West)
    mask_veg = (y < height // 2) & (x < width // 2)
    ground_truth[mask_veg] = 1
    
    # Zone 2: Water body (Central meandering lake/stream)
    stream_center = width // 2 + 0.15 * width * np.sin(2.0 * np.pi * y / height)
    mask_water = np.abs(x - stream_center) < (width * 0.12)
    ground_truth[mask_water] = 2
    
    # Zone 3: Soil (South-West)
    mask_soil = (y >= height // 2) & (x < width // 2) & (~mask_water)
    ground_truth[mask_soil] = 3
    
    # Zone 4: Built-up (North-East)
    mask_built = (y < height // 2) & (x >= width // 2) & (~mask_water)
    ground_truth[mask_built] = 4
    
    # Zone 5: Mineral (South-East)
    mask_mineral = (y >= height // 2) & (x >= width // 2) & (~mask_water)
    ground_truth[mask_mineral] = 5
    
    # 4. Construct Clean Hyperspectral Cube from Linear Mixture Model
    cube = np.zeros((height, width, bands), dtype=np.float32)
    
    for class_idx, name in enumerate(endmember_keys, start=1):
        mask = (ground_truth == class_idx)
        if np.any(mask):
            spec = signatures[name]
            # Add subtle intra-class spatial variation (5% random perturbation)
            spatial_jitter = 1.0 + 0.05 * rng.standard_normal((np.count_nonzero(mask), 1))
            cube[mask, :] = spec[np.newaxis, :] * spatial_jitter
            
    # Soft mixture smoothing at boundaries using 3x3 local blending
    from scipy.ndimage import uniform_filter
    smoothed_cube = np.zeros_like(cube)
    for b in range(bands):
        smoothed_cube[:, :, b] = uniform_filter(cube[:, :, b], size=3)
    # Blend 85% pure signature with 15% spatial neighborhood mixture
    cube = 0.85 * cube + 0.15 * smoothed_cube
    
    # 5. Add Controlled Sensor Noise
    additive_noise = rng.normal(0.0, noise_level, size=cube.shape).astype(np.float32)
    cube += additive_noise
    
    known_bad_bands = []
    
    # 6. Inject Realistic Hyperspectral Degradations
    if inject_bad_bands and bands >= 10:
        # A. Atmospheric Water Absorption Bands (around 1400nm and 1900nm)
        for b_idx, wl in enumerate(wavelengths):
            if (1350.0 <= wl <= 1450.0) or (1800.0 <= wl <= 1950.0):
                # Severe attenuation and high noise
                attenuation = 0.05 + 0.05 * rng.uniform(0.0, 1.0)
                absorption_noise = rng.normal(0.0, 0.15, size=(height, width)).astype(np.float32)
                cube[:, :, b_idx] = cube[:, :, b_idx] * attenuation + absorption_noise
                known_bad_bands.append(b_idx)
                
        # B. Constant/Dead Band (zero or constant radiance sensor failure)
        dead_band_idx = min(3, bands - 1)
        cube[:, :, dead_band_idx] = 0.0
        known_bad_bands.append(dead_band_idx)
        
        # C. High-Noise / Striping Band
        noisy_band_idx = min(bands - 2, bands - 1)
        striping = np.zeros((height, width), dtype=np.float32)
        striping[:, ::4] += 0.35  # periodic detector striping
        striping_noise = rng.normal(0.0, 0.25, size=(height, width)).astype(np.float32)
        cube[:, :, noisy_band_idx] += (striping + striping_noise)
        known_bad_bands.append(noisy_band_idx)
        
    # Clip reflectance safely to non-negative values
    cube = np.clip(cube, 0.0, 1.5).astype(np.float32)
    
    metadata: Dict[str, Any] = {
        "dataset_name": "Synthetic_Hyperspectral_Benchmark",
        "is_synthetic": True,
        "description": "Physics-inspired synthetic hyperspectral cube with 5 land-cover classes, calibrated noise, atmospheric absorption, and detector artifacts.",
        "height": height,
        "width": width,
        "bands": bands,
        "dtype": str(cube.dtype),
        "wavelengths": wavelengths.tolist(),
        "wavelength_unit": "nm",
        "has_ground_truth": True,
        "class_names": class_names,
        "known_bad_bands": sorted(list(set(known_bad_bands))),
        "noise_std_baseline": noise_level
    }
    
    return cube, ground_truth, metadata
