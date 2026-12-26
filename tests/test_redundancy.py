"""
Unit Tests for Inter-Band Correlation and Redundancy Analysis.
"""

import pytest
import numpy as np

from src.redundancy_analysis import (
    compute_correlation_matrix,
    identify_redundant_pairs,
    find_redundancy_clusters,
    compute_per_band_redundancy_score
)


def test_correlation_matrix_properties():
    # 5 random bands
    cube = np.random.rand(24, 24, 5).astype(np.float32)
    corr = compute_correlation_matrix(cube)
    
    assert corr.shape == (5, 5)
    # Symmetry: R == R.T
    np.testing.assert_allclose(corr, corr.T, atol=1e-5)
    # Diagonal is 1.0
    np.testing.assert_allclose(np.diag(corr), np.ones(5), atol=1e-5)
    # Values bounded in [-1.0, 1.0]
    assert np.all(corr >= -1.0) and np.all(corr <= 1.0)


def test_identical_correlated_bands():
    """Two identical bands should have Pearson correlation = 1.0."""
    cube = np.zeros((30, 30, 3), dtype=np.float32)
    base_band = np.random.rand(30, 30).astype(np.float32)
    cube[:, :, 0] = base_band
    cube[:, :, 1] = base_band  # Identical duplicate band
    cube[:, :, 2] = np.random.rand(30, 30).astype(np.float32)
    
    corr = compute_correlation_matrix(cube)
    assert corr[0, 1] == pytest.approx(1.0, abs=1e-4)
    
    redundant_pairs = identify_redundant_pairs(corr, threshold=0.99)
    assert len(redundant_pairs) >= 1
    assert redundant_pairs[0]["band_1"] == 0
    assert redundant_pairs[0]["band_2"] == 1


def test_constant_band_in_correlation():
    """Ensure constant band doesn't produce NaN or divide-by-zero in correlation."""
    cube = np.random.rand(20, 20, 3).astype(np.float32)
    cube[:, :, 1] = 0.5  # Constant band
    
    corr = compute_correlation_matrix(cube)
    assert not np.any(np.isnan(corr))
    assert not np.any(np.isinf(corr))
    assert corr[1, 1] == 1.0
    assert corr[0, 1] == 0.0


def test_redundancy_clusters():
    # Construct a correlation matrix with known cluster (0, 1, 2)
    corr = np.array([
        [1.0, 0.95, 0.92, 0.10],
        [0.95, 1.0, 0.94, 0.15],
        [0.92, 0.94, 1.0, 0.05],
        [0.10, 0.15, 0.05, 1.0]
    ], dtype=np.float32)
    
    clusters = find_redundancy_clusters(corr, threshold=0.90)
    assert len(clusters) == 1
    assert clusters[0] == [0, 1, 2]
