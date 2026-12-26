"""
Unit Tests for Adaptive Band Selection Algorithms and Baselines.
"""

import pytest
import numpy as np

from src.adaptive_selection import (
    adaptive_greedy_selection,
    topk_quality_selection,
    uniform_spacing_selection
)


def test_greedy_selection_target_k():
    b = 20
    q_scores = list(np.linspace(0.1, 0.9, b))
    corr = np.eye(b, dtype=np.float32)
    # Give slight random correlation
    for i in range(b):
        for j in range(b):
            if i != j:
                corr[i, j] = 0.3
                
    res = adaptive_greedy_selection(q_scores, corr, target_k=5)
    assert len(res["selected_indices"]) == 5
    assert res["final_k"] == 5
    assert res["reduction_ratio"] == 75.0  # (1 - 5/20) * 100


def test_redundancy_avoidance():
    """Verify that a highly correlated band is rejected even if its quality score is high."""
    # Band 19: Quality 0.95 (best)
    # Band 18: Quality 0.94 (second best, but 0.98 correlated with Band 19!)
    # Band 10: Quality 0.80 (independent, corr 0.20 with Band 19)
    q_scores = [0.2] * 20
    q_scores[19] = 0.95
    q_scores[18] = 0.94
    q_scores[10] = 0.80
    
    corr = np.eye(20, dtype=np.float32)
    corr[19, 18] = corr[18, 19] = 0.98  # Highly redundant!
    corr[19, 10] = corr[10, 19] = 0.20
    
    res = adaptive_greedy_selection(
        quality_scores=q_scores,
        corr_matrix=corr,
        target_k=2,
        max_correlation_threshold=0.85
    )
    
    # Selected should be 19 and 10; Band 18 must be rejected due to redundancy with Band 19!
    assert 19 in res["selected_indices"]
    assert 18 not in res["selected_indices"]
    assert 10 in res["selected_indices"]
    
    # Check rejection explanation for Band 18
    rej_reason = res["explanations_rejected"][18]
    assert "Redundant with already selected Band 19" in rej_reason


def test_minimum_quality_gate():
    """Bands below min quality threshold are rejected."""
    q_scores = [0.05, 0.08, 0.80, 0.85]
    corr = np.eye(4, dtype=np.float32)
    
    res = adaptive_greedy_selection(
        quality_scores=q_scores,
        corr_matrix=corr,
        target_k=2,
        min_quality_threshold=0.15
    )
    
    assert res["selected_indices"] == [2, 3]
    assert "Low overall quality score" in res["explanations_rejected"][0]


def test_selection_percentage():
    b = 40
    q_scores = list(np.random.rand(b))
    corr = np.eye(b, dtype=np.float32)
    
    res = adaptive_greedy_selection(
        quality_scores=q_scores,
        corr_matrix=corr,
        selection_percentage=25.0  # 25% of 40 = 10 bands
    )
    assert len(res["selected_indices"]) == 10


def test_topk_and_uniform_baselines():
    q_scores = [0.1, 0.5, 0.9, 0.3, 0.7]
    corr = np.eye(5, dtype=np.float32)
    
    topk_res = topk_quality_selection(q_scores, corr, target_k=2)
    # Highest quality bands are idx 2 (0.9) and idx 4 (0.7)
    assert topk_res["selected_indices"] == [2, 4]
    
    uniform_res = uniform_spacing_selection(q_scores, corr, target_k=3)
    assert len(uniform_res["selected_indices"]) == 3


@pytest.mark.parametrize("dims", [(16, 16, 10), (32, 48, 25), (50, 30, 40)])
def test_different_cube_dimensions(dims):
    """Ensure pipeline works across arbitrary spatial and spectral dimensions."""
    h, w, b = dims
    cube = np.random.rand(h, w, b).astype(np.float32)
    from src.noise_estimation import estimate_cube_noise
    from src.snr_estimation import estimate_cube_snr
    from src.redundancy_analysis import compute_correlation_matrix
    from src.quality_scoring import calculate_band_quality_scores
    
    noise_res = estimate_cube_noise(cube)
    snr_res = estimate_cube_snr(cube, noise_stds=noise_res["noise_stds"])
    corr = compute_correlation_matrix(cube)
    scores_res = calculate_band_quality_scores(
        snr_list=snr_res["snr_db_per_band"],
        entropy_list=[float(np.random.rand()) for _ in range(b)],
        noise_list=noise_res["noise_stds"],
        redundancy_list=[0.5] * b
    )
    sel = adaptive_greedy_selection(scores_res["quality_scores"], corr, target_k=max(1, b // 3))
    assert len(sel["selected_indices"]) == max(1, b // 3)


@pytest.mark.parametrize("k_target", [1, 5, 20])
def test_different_selection_counts(k_target):
    b = 20
    q_scores = list(np.random.rand(b))
    corr = np.eye(b, dtype=np.float32)
    sel = adaptive_greedy_selection(q_scores, corr, target_k=k_target)
    assert len(sel["selected_indices"]) == k_target


def test_invalid_selection_parameters():
    """Verify handling of extreme/invalid user parameters (e.g. k > B, k <= 0)."""
    b = 10
    q_scores = list(np.random.rand(b))
    corr = np.eye(b, dtype=np.float32)
    
    # Requesting more bands than exist clamps to total bands
    sel_over = adaptive_greedy_selection(q_scores, corr, target_k=999)
    assert len(sel_over["selected_indices"]) == b
    
    # Requesting 0 or negative clamps to at least 1 band
    sel_zero = adaptive_greedy_selection(q_scores, corr, target_k=0)
    assert len(sel_zero["selected_indices"]) >= 1
    
    # Empty inputs
    empty_sel = adaptive_greedy_selection([], np.zeros((0, 0)))
    assert empty_sel["selected_indices"] == []
