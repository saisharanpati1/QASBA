"""
Evaluation and Comparison Module for QASBA.

Provides:
1. Multi-method spectral band selection comparative benchmarking:
   - All bands vs Top-K Quality vs QASBA Adaptive Selection vs Uniform Sampling.
   - Evaluates band count, reduction ratio, mean quality, inter-band redundancy, noise statistics.
2. Supervised classification evaluation on ground-truth labeled pixels:
   - Random Forest and Support Vector Machine (SVM) classifiers.
   - Proper stratified train/test splitting.
   - Reports Overall Accuracy (OA), Macro & Weighted Precision, Recall, F1-Score.
   - Confusion matrix calculation and runtime benchmarking.
"""

from typing import List, Dict, Any, Optional, Tuple, Union
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix


def compare_selection_methods(
    quality_scores: List[float],
    corr_matrix: np.ndarray,
    noise_stds: List[float],
    method_results: Dict[str, List[int]],
    timing_dict: Optional[Dict[str, float]] = None
) -> pd.DataFrame:
    """
    Compare multiple selection strategies across technical quality, redundancy, and compression metrics.
    
    Parameters
    ----------
    quality_scores : List[float]
    corr_matrix : np.ndarray, shape (B, B)
    noise_stds : List[float]
    method_results : dict
        Mapping method_name -> list of selected band indices.
    timing_dict : dict, optional
        Execution times per method.
        
    Returns
    -------
    comparison_df : pd.DataFrame
    """
    b_total = len(quality_scores)
    abs_corr = np.abs(corr_matrix)
    rows = []

    # Always include All Bands baseline
    all_bands = list(range(b_total))
    full_methods = {"All Bands (Full Spectrum)": all_bands, **method_results}

    for method_name, bands in full_methods.items():
        k = len(bands)
        if k == 0:
            continue
            
        reduction_pct = 100.0 * (1.0 - (k / b_total))
        avg_q = float(np.mean([quality_scores[idx] for idx in bands]))
        avg_noise = float(np.mean([noise_stds[idx] for idx in bands]))
        
        if k > 1:
            sub_corrs = [abs_corr[bi, bj] for i_idx, bi in enumerate(bands) for bj in bands[i_idx + 1:]]
            mean_corr = float(np.mean(sub_corrs)) if sub_corrs else 0.0
        else:
            mean_corr = 0.0
            
        elapsed = timing_dict.get(method_name, 0.0) if timing_dict else 0.0

        rows.append({
            "Selection Method": method_name,
            "Selected Bands": k,
            "Dimensionality Reduction (%)": round(reduction_pct, 2),
            "Avg Quality Score": round(avg_q, 4),
            "Mean Inter-Band Redundancy (|r|)": round(mean_corr, 4),
            "Avg Noise Std": round(avg_noise, 5),
            "Runtime (s)": round(elapsed, 4)
        })

    return pd.DataFrame(rows)


def run_classification_benchmark(
    cube: np.ndarray,
    ground_truth: np.ndarray,
    selected_bands: Optional[List[int]] = None,
    classifier_type: str = "rf",
    train_ratio: float = 0.30,
    seed: int = 42,
    ignore_background: bool = True
) -> Dict[str, Any]:
    """
    Perform a supervised classification experiment on ground-truth labeled pixels.
    
    Parameters
    ----------
    cube : np.ndarray, shape (H, W, B)
    ground_truth : np.ndarray, shape (H, W)
    selected_bands : list of int, optional
        Band indices to use as features. If None, uses all bands.
    classifier_type : str
        'rf' (Random Forest) or 'svm' (Support Vector Machine).
    train_ratio : float
        Fraction of labeled samples used for training (default 0.30 = 30% train, 70% test).
    seed : int
        Random seed for train/test split.
    ignore_background : bool
        If True, ignores class 0 (unlabeled/background).
        
    Returns
    -------
    result : dict
        - overall_accuracy: float
        - macro_precision: float
        - macro_recall: float
        - macro_f1: float
        - weighted_f1: float
        - confusion_matrix: np.ndarray
        - class_labels: List[int]
        - train_samples: int
        - test_samples: int
        - n_features: int
        - train_time_s: float
        - inference_time_s: float
        - classifier_name: str
    """
    h, w, b = cube.shape
    if ground_truth.shape != (h, w):
        raise ValueError(f"Ground truth spatial dimensions {ground_truth.shape} != cube {(h, w)}")

    # Extract features
    if selected_bands is not None:
        sub_cube = cube[:, :, selected_bands]
    else:
        sub_cube = cube
        selected_bands = list(range(b))

    X = sub_cube.reshape(-1, len(selected_bands))
    y = ground_truth.ravel()

    # Filter out unlabeled/background pixels (label == 0)
    if ignore_background:
        mask = (y > 0)
        X = X[mask]
        y = y[mask]

    if len(y) < 20:
        raise ValueError(f"Insufficient labeled samples for classification (found {len(y)} samples)")

    unique_classes, counts = np.unique(y, return_counts=True)
    if len(unique_classes) < 2:
        raise ValueError("At least 2 distinct classes are required for classification benchmarking.")

    # Stratified train/test split
    # For classes with very few samples (e.g. < 2), handle gracefully
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=(1.0 - train_ratio), random_state=seed, stratify=y
        )
    except ValueError:
        # Non-stratified fallback if class has only 1 sample
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=(1.0 - train_ratio), random_state=seed, stratify=None
        )

    # Initialize model
    if classifier_type.lower() == "svm":
        clf = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=seed)
        clf_name = "Support Vector Machine (RBF)"
    else:
        clf = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=seed)
        clf_name = "Random Forest (100 Trees)"

    # Train
    t0 = time.time()
    clf.fit(X_train, y_train)
    t_train = time.time() - t0

    # Test
    t1 = time.time()
    y_pred = clf.predict(X_test)
    t_infer = time.time() - t1

    # Metrics
    oa = float(accuracy_score(y_test, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=unique_classes)

    return {
        "overall_accuracy": oa,
        "macro_precision": float(p_macro),
        "macro_recall": float(r_macro),
        "macro_f1": float(f1_macro),
        "weighted_f1": float(f1_weighted),
        "confusion_matrix": cm,
        "class_labels": [int(c) for c in unique_classes],
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "n_features": len(selected_bands),
        "train_time_s": t_train,
        "inference_time_s": t_infer,
        "classifier_name": clf_name
    }
