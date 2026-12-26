"""
Quality Scoring Module for Spectral Bands in QASBA.

Implements a transparent, configurable, normalized multi-criteria objective function:

Equation:
    Score(b) = w_snr * norm(SNR(b))
             + w_info * norm(Entropy(b))
             + w_noise * (1.0 - norm(Noise(b)))
             + w_red * (1.0 - norm(Redundancy(b)))

Properties:
- All metric components are normalized to [0, 1] using min-max scaling with epsilon protection.
- Weights are automatically normalized to sum to 1.0.
- Resulting Quality Score is strictly bounded in [0.0, 1.0].
- Higher score strictly and consistently represents a better, more informative, and cleaner band.
- Dead / zero-variance bands are explicitly identified and penalized.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import numpy as np


@dataclass
class QualityWeights:
    """Configurable weights for the multi-criteria band quality score."""
    w_snr: float = 0.35        # Importance of high Signal-to-Noise Ratio
    w_info: float = 0.25       # Importance of Shannon Entropy (information content)
    w_noise: float = 0.25      # Penalty for high noise level (1 - normalized noise)
    w_redundancy: float = 0.15 # Penalty for high redundancy (1 - normalized redundancy)

    def normalized(self) -> "QualityWeights":
        """Return normalized weights that sum to 1.0."""
        total = self.w_snr + self.w_info + self.w_noise + self.w_redundancy
        if total <= 1e-9:
            # Equal weighting fallback
            return QualityWeights(0.25, 0.25, 0.25, 0.25)
        return QualityWeights(
            w_snr=self.w_snr / total,
            w_info=self.w_info / total,
            w_noise=self.w_noise / total,
            w_redundancy=self.w_redundancy / total
        )

    def to_dict(self) -> Dict[str, float]:
        norm = self.normalized()
        return {
            "w_snr": norm.w_snr,
            "w_info": norm.w_info,
            "w_noise": norm.w_noise,
            "w_redundancy": norm.w_redundancy
        }


def _minmax_scale(values: List[float], eps: float = 1e-9) -> np.ndarray:
    """Scale a 1D list of floats to [0.0, 1.0]."""
    arr = np.array(values, dtype=np.float32)
    v_min = float(np.min(arr))
    v_max = float(np.max(arr))
    diff = v_max - v_min
    if diff <= eps:
        # All values identical: assign neutral 0.5
        return np.full_like(arr, 0.5)
    return (arr - v_min) / diff


def calculate_band_quality_scores(
    snr_list: List[float],
    entropy_list: List[float],
    noise_list: List[float],
    redundancy_list: List[float],
    weights: Optional[QualityWeights] = None,
    constant_bands: Optional[List[int]] = None
) -> Dict[str, Any]:
    """
    Calculate normalized quality scores for all spectral bands.
    
    Parameters
    ----------
    snr_list : List[float]
        Per-band estimated SNR in dB.
    entropy_list : List[float]
        Per-band Shannon entropy in bits.
    noise_list : List[float]
        Per-band noise standard deviations.
    redundancy_list : List[float]
        Per-band redundancy scores (mean pairwise correlations).
    weights : QualityWeights, optional
        User-defined criteria weights. Default: (0.35, 0.25, 0.25, 0.15).
    constant_bands : List[int], optional
        Indices of dead/constant bands to force-penalize to 0.0.
        
    Returns
    -------
    result : dict
        - quality_scores: List[float] per-band scores in [0.0, 1.0]
        - ranked_indices: List[int] band indices sorted descending by quality
        - normalized_components: dict of arrays (snr_norm, info_norm, noise_clean_norm, indep_norm)
        - weights_used: dict of normalized weights
        - formula_latex: str LaTeX representation of the scoring formula
    """
    b = len(snr_list)
    if not (b == len(entropy_list) == len(noise_list) == len(redundancy_list)):
        raise ValueError(f"Input metric lists must have identical length: snr={b}, entropy={len(entropy_list)}, noise={len(noise_list)}, red={len(redundancy_list)}")

    if b == 0:
        return {
            "quality_scores": [],
            "ranked_indices": [],
            "normalized_components": {},
            "weights_used": {},
            "formula_latex": ""
        }

    w = (weights or QualityWeights()).normalized()
    
    # 1. Normalize individual components to [0, 1]
    norm_snr = _minmax_scale(snr_list)
    norm_info = _minmax_scale(entropy_list)
    norm_noise = _minmax_scale(noise_list)
    norm_red = _minmax_scale(redundancy_list)
    
    # Inverted noise: higher is better (cleaner band)
    noise_cleanliness = 1.0 - norm_noise
    # Inverted redundancy: higher is better (more unique / independent information)
    information_independence = 1.0 - norm_red
    
    # 2. Multi-criteria linear combination
    scores = (
        w.w_snr * norm_snr +
        w.w_info * norm_info +
        w.w_noise * noise_cleanliness +
        w.w_redundancy * information_independence
    )
    
    # 3. Explicitly zero-out dead/constant bands
    if constant_bands:
        for cb in constant_bands:
            if 0 <= cb < b:
                scores[cb] = 0.0
                
    scores = np.clip(scores, 0.0, 1.0)
    scores_list = [float(s) for s in scores]
    
    # Rank indices from highest quality (best) to lowest (worst)
    ranked_indices = [int(idx) for idx in np.argsort(-scores)]
    
    formula_latex = (
        r"\text{Quality}(b) = w_{\text{snr}} \cdot \widetilde{\text{SNR}}(b) "
        r"+ w_{\text{info}} \cdot \widetilde{\text{Entropy}}(b) "
        r"+ w_{\text{noise}} \cdot (1 - \widetilde{\sigma_n}(b)) "
        r"+ w_{\text{red}} \cdot (1 - \widetilde{\text{Redundancy}}(b))"
    )
    
    return {
        "quality_scores": scores_list,
        "ranked_indices": ranked_indices,
        "normalized_components": {
            "norm_snr": norm_snr.tolist(),
            "norm_info": norm_info.tolist(),
            "noise_cleanliness": noise_cleanliness.tolist(),
            "independence": information_independence.tolist()
        },
        "weights_used": w.to_dict(),
        "formula_latex": formula_latex
    }
