"""
Unit Tests for QASBA Noise Estimation, Quality Metrics, and SNR Estimation.
"""

import pytest
import numpy as np

from src.preprocessing import clean_cube, detect_constant_bands, normalize_cube
from src.noise_estimation import (
    estimate_noise_laplacian_mad,
    estimate_noise_local_diff,
    estimate_noise_homogeneous_patches,
    estimate_cube_noise
)
from src.snr_estimation import (
    estimate_band_snr,
    estimate_cube_snr,
    calculate_reference_snr
)
from src.quality_metrics import (
    calculate_entropy,
    calculate_variance,
    calculate_gradient_energy,
    calculate_dynamic_range,
    compute_cube_quality_metrics
)
from src.quality_scoring import (
    QualityWeights,
    calculate_band_quality_scores
)


def test_constant_spectral_band():
    """Constant band has zero variance, zero noise, zero entropy, and is safely detected."""
    constant_band = np.full((32, 32), 0.42, dtype=np.float32)
    
    # Noise should be 0.0 without division by zero
    noise_mad = estimate_noise_laplacian_mad(constant_band)
    noise_diff = estimate_noise_local_diff(constant_band)
    noise_homo = estimate_noise_homogeneous_patches(constant_band)
    
    assert noise_mad == 0.0
    assert noise_diff == 0.0
    assert noise_homo == 0.0
    
    # Entropy of constant band is 0.0 bits
    entropy = calculate_entropy(constant_band)
    assert entropy == 0.0
    
    # Variance is 0.0
    var = calculate_variance(constant_band)
    assert var == 0.0
    
    # SNR should be safe floor (-10 dB)
    snr = estimate_band_snr(constant_band)
    assert snr == -10.0


def test_near_zero_variance():
    """Near-constant band with epsilon fluctuations."""
    near_zero = np.full((32, 32), 0.5, dtype=np.float32) + np.random.normal(0, 1e-9, (32, 32)).astype(np.float32)
    noise_mad = estimate_noise_laplacian_mad(near_zero)
    assert noise_mad >= 0.0
    snr = estimate_band_snr(near_zero)
    assert not np.isnan(snr)
    assert not np.isinf(snr)


def test_nan_and_inf_handling():
    """Ensure NaN and Inf values are safely identified and imputed."""
    cube = np.random.rand(20, 20, 5).astype(np.float32)
    cube[2, 3, 0] = np.nan
    cube[4, 5, 1] = np.inf
    cube[6, 7, 2] = -np.inf
    
    cleaned, stats = clean_cube(cube)
    assert stats["nan_count"] == 1
    assert stats["inf_count"] == 2
    assert stats["total_invalid"] == 3
    assert not np.any(np.isnan(cleaned))
    assert not np.any(np.isinf(cleaned))


def test_constant_bands_detection():
    cube = np.random.rand(16, 16, 4).astype(np.float32)
    cube[:, :, 1] = 0.0  # dead band
    cube[:, :, 3] = 1.0  # saturated constant band
    
    dead_bands = detect_constant_bands(cube)
    assert dead_bands == [1, 3]


def test_reference_snr_calculation():
    clean = np.ones((32, 32), dtype=np.float32)
    noisy = clean + np.random.normal(0, 0.1, (32, 32)).astype(np.float32)
    
    ref_snr = calculate_reference_snr(noisy, clean)
    assert 15.0 <= ref_snr <= 25.0  # Approx 20 dB for sigma=0.1 on signal=1.0


def test_quality_scoring_weights_normalization():
    weights = QualityWeights(w_snr=2.0, w_info=2.0, w_noise=2.0, w_redundancy=2.0)
    norm_w = weights.normalized()
    assert norm_w.w_snr == pytest.approx(0.25)
    assert norm_w.w_info == pytest.approx(0.25)
    assert norm_w.w_noise == pytest.approx(0.25)
    assert norm_w.w_redundancy == pytest.approx(0.25)


def test_quality_scores_bounds():
    """Verify Quality Scores are strictly bounded in [0.0, 1.0]."""
    b = 10
    snr_list = list(np.random.uniform(-5.0, 45.0, b))
    entropy_list = list(np.random.uniform(2.0, 7.5, b))
    noise_list = list(np.random.uniform(0.01, 0.15, b))
    redundancy_list = list(np.random.uniform(0.4, 0.95, b))
    
    res = calculate_band_quality_scores(
        snr_list=snr_list,
        entropy_list=entropy_list,
        noise_list=noise_list,
        redundancy_list=redundancy_list
    )
    
    scores = res["quality_scores"]
    assert len(scores) == b
    for s in scores:
        assert 0.0 <= s <= 1.0
