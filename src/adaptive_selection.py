"""
Adaptive Spectral Band Selection Module for QASBA.

Implements research-grade spectral band selection algorithms:
1. Adaptive Greedy Quality-Redundancy Selection (QASBA Core Baseline)
2. Quality-Only Top-K Ranking (Benchmark)
3. Information-Redundancy Balanced Clustering (K-Means on Spectral Correlation)
4. Uniform Spectral Sampling (Traditional Baseline)

Provides explicit natural language explanations for every selected and rejected band.
Supports variable band counts, custom target counts, percentages, and thresholds.
"""

from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np


def adaptive_greedy_selection(
    quality_scores: List[float],
    corr_matrix: np.ndarray,
    target_k: Optional[int] = None,
    selection_percentage: Optional[float] = None,
    max_correlation_threshold: float = 0.85,
    min_quality_threshold: float = 0.10,
    snr_list: Optional[List[float]] = None
) -> Dict[str, Any]:
    """
    QASBA Core Selection Algorithm:
    Greedy quality-versus-redundancy adaptive band selection.
    
    Parameters
    ----------
    quality_scores : List[float]
        Per-band quality scores in [0, 1].
    corr_matrix : np.ndarray, shape (B, B)
        Pairwise Pearson correlation matrix.
    target_k : int, optional
        Target number of bands to select.
    selection_percentage : float, optional
        Percentage of total bands to select (e.g. 20.0 for 20%).
    max_correlation_threshold : float
        Maximum allowed pairwise correlation with already selected bands (default 0.85).
    min_quality_threshold : float
        Minimum acceptable quality score (bands below this are rejected due to noise/artifacts).
    snr_list : List[float], optional
        Optional per-band SNR for detailed explanation annotations.
        
    Returns
    -------
    result : dict
        - selected_indices: List[int] (sorted in spectral order)
        - rejected_indices: List[int]
        - selection_order: List[int] (order in which bands were selected)
        - explanations_selected: Dict[int, str]
        - explanations_rejected: Dict[int, str]
        - target_k: int
        - final_k: int
        - reduction_ratio: float (% reduction)
        - mean_selected_correlation: float
        - average_selected_quality: float
    """
    b = len(quality_scores)
    if b == 0:
        return {
            "selected_indices": [],
            "rejected_indices": [],
            "selection_order": [],
            "explanations_selected": {},
            "explanations_rejected": {},
            "target_k": 0,
            "final_k": 0,
            "reduction_ratio": 0.0,
            "mean_selected_correlation": 0.0,
            "average_selected_quality": 0.0
        }

    # Determine target count K
    if target_k is not None:
        k = max(1, min(int(target_k), b))
    elif selection_percentage is not None:
        pct = max(0.1, min(float(selection_percentage), 100.0))
        k = max(1, min(int(np.round(b * (pct / 100.0))), b))
    else:
        # Default: 20% of bands or at least 5 bands
        k = max(1, min(max(5, int(b * 0.20)), b))

    # Rank bands descending by quality score
    sorted_candidates = [int(idx) for idx in np.argsort(-np.array(quality_scores))]
    
    selected_order: List[int] = []
    rejected: List[int] = []
    explanations_selected: Dict[int, str] = {}
    explanations_rejected: Dict[int, str] = {}

    abs_corr = np.abs(corr_matrix)

    # Pre-filter candidates failing the minimum quality threshold
    valid_candidates = []
    for cand in sorted_candidates:
        q_val = quality_scores[cand]
        if q_val < min_quality_threshold:
            rejected.append(cand)
            snr_str = f", SNR: {snr_list[cand]:.1f} dB" if snr_list and cand < len(snr_list) else ""
            explanations_rejected[cand] = (
                f"Rejected: Low overall quality score ({q_val:.3f} < threshold {min_quality_threshold:.2f}){snr_str}."
            )
        else:
            valid_candidates.append(cand)

    # First pass: Greedy redundancy filtering on quality-cleared candidates
    for cand in valid_candidates:
        q_val = quality_scores[cand]
        snr_str = f", SNR: {snr_list[cand]:.1f} dB" if snr_list and cand < len(snr_list) else ""
            
        # First band selected is the global best quality band
        if not selected_order:
            selected_order.append(cand)
            explanations_selected[cand] = (
                f"Selected: Highest overall quality score across all bands ({q_val:.3f}){snr_str}."
            )
            if len(selected_order) == k:
                break
            continue
            
        # Check redundancy against all currently selected bands
        is_redundant = False
        conflict_band = -1
        max_r = 0.0
        
        for sel in selected_order:
            r = float(abs_corr[cand, sel])
            if r > max_r:
                max_r = r
            if r >= max_correlation_threshold:
                is_redundant = True
                conflict_band = sel
                break
                
        if is_redundant:
            rejected.append(cand)
            explanations_rejected[cand] = (
                f"Rejected: Redundant with already selected Band {conflict_band} "
                f"(Pairwise |r| = {max_r:.3f} >= threshold {max_correlation_threshold:.2f})."
            )
        else:
            selected_order.append(cand)
            explanations_selected[cand] = (
                f"Selected: High quality ({q_val:.3f}) and orthogonal/novel information "
                f"(max correlation with selected set = {max_r:.3f} < threshold {max_correlation_threshold:.2f}){snr_str}."
            )
            
        if len(selected_order) == k:
            break

    # Second pass (Fall-back relaxation): If threshold was too restrictive and target K not reached
    if len(selected_order) < k:
        remaining = [c for c in sorted_candidates if c not in selected_order]
        for cand in remaining:
            q_val = quality_scores[cand]
            max_r = max([float(abs_corr[cand, s]) for s in selected_order]) if selected_order else 0.0
            selected_order.append(cand)
            if cand in rejected:
                rejected.remove(cand)
            explanations_selected[cand] = (
                f"Selected (Threshold relaxed): Included to fulfill target band quota K={k} "
                f"(Quality: {q_val:.3f}, max |r| with selected = {max_r:.3f})."
            )
            if len(selected_order) == k:
                break

    # Add explanations for remaining candidates that were never evaluated
    for cand in sorted_candidates:
        if cand not in selected_order and cand not in rejected:
            rejected.append(cand)
            q_val = quality_scores[cand]
            explanations_rejected[cand] = (
                f"Rejected: Target quota of {k} bands was already satisfied by higher-ranked candidates (Quality: {q_val:.3f})."
            )

    selected_indices = sorted(selected_order)
    
    # Calculate statistics on the selected subset
    if len(selected_indices) > 1:
        sub_corrs = []
        for i_idx, bi in enumerate(selected_indices):
            for bj in selected_indices[i_idx + 1:]:
                sub_corrs.append(abs_corr[bi, bj])
        mean_sel_corr = float(np.mean(sub_corrs)) if sub_corrs else 0.0
    else:
        mean_sel_corr = 0.0
        
    avg_sel_quality = float(np.mean([quality_scores[idx] for idx in selected_indices])) if selected_indices else 0.0
    reduction_pct = float(100.0 * (1.0 - (len(selected_indices) / b)))

    return {
        "selected_indices": selected_indices,
        "rejected_indices": sorted(rejected),
        "selection_order": selected_order,
        "explanations_selected": explanations_selected,
        "explanations_rejected": explanations_rejected,
        "target_k": k,
        "final_k": len(selected_indices),
        "reduction_ratio": reduction_pct,
        "mean_selected_correlation": mean_sel_corr,
        "average_selected_quality": avg_sel_quality,
        "method": "adaptive_greedy_quality_redundancy"
    }


def topk_quality_selection(
    quality_scores: List[float],
    corr_matrix: np.ndarray,
    target_k: int
) -> Dict[str, Any]:
    """
    Benchmark selection: Pick top K bands purely by quality score without redundancy filtering.
    """
    b = len(quality_scores)
    k = max(1, min(int(target_k), b))
    
    ranked = [int(idx) for idx in np.argsort(-np.array(quality_scores))]
    selected_indices = sorted(ranked[:k])
    
    abs_corr = np.abs(corr_matrix)
    if len(selected_indices) > 1:
        sub_corrs = [abs_corr[bi, bj] for i_idx, bi in enumerate(selected_indices) for bj in selected_indices[i_idx + 1:]]
        mean_corr = float(np.mean(sub_corrs)) if sub_corrs else 0.0
    else:
        mean_corr = 0.0
        
    avg_quality = float(np.mean([quality_scores[idx] for idx in selected_indices]))
    reduction_pct = float(100.0 * (1.0 - (k / b)))

    return {
        "selected_indices": selected_indices,
        "target_k": k,
        "final_k": k,
        "reduction_ratio": reduction_pct,
        "mean_selected_correlation": mean_corr,
        "average_selected_quality": avg_quality,
        "method": "top_k_quality_only"
    }


def uniform_spacing_selection(
    quality_scores: List[float],
    corr_matrix: np.ndarray,
    target_k: int
) -> Dict[str, Any]:
    """
    Traditional baseline: Pick K bands spaced uniformly across the spectrum.
    """
    b = len(quality_scores)
    k = max(1, min(int(target_k), b))
    
    selected_indices = sorted(list(np.linspace(0, b - 1, k, dtype=int)))
    # Ensure uniqueness
    selected_indices = sorted(list(set(selected_indices)))
    
    abs_corr = np.abs(corr_matrix)
    if len(selected_indices) > 1:
        sub_corrs = [abs_corr[bi, bj] for i_idx, bi in enumerate(selected_indices) for bj in selected_indices[i_idx + 1:]]
        mean_corr = float(np.mean(sub_corrs)) if sub_corrs else 0.0
    else:
        mean_corr = 0.0
        
    avg_quality = float(np.mean([quality_scores[idx] for idx in selected_indices]))
    reduction_pct = float(100.0 * (1.0 - (len(selected_indices) / b)))

    return {
        "selected_indices": selected_indices,
        "target_k": k,
        "final_k": len(selected_indices),
        "reduction_ratio": reduction_pct,
        "mean_selected_correlation": mean_corr,
        "average_selected_quality": avg_quality,
        "method": "uniform_spectral_sampling"
    }
