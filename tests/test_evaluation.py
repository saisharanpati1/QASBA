"""
Unit Tests for Evaluation and Classification Benchmark Module.
"""

import pytest
import numpy as np
import pandas as pd

from src.evaluation import compare_selection_methods, run_classification_benchmark
from src.synthetic_data import generate_synthetic_cube


def test_compare_selection_methods():
    b = 15
    q_scores = list(np.random.rand(b))
    corr = np.eye(b, dtype=np.float32)
    noise_stds = list(np.random.uniform(0.01, 0.05, b))
    
    methods_dict = {
        "Top-5 Quality": [1, 2, 3, 4, 5],
        "Adaptive-3": [0, 7, 14]
    }
    
    df = compare_selection_methods(
        quality_scores=q_scores,
        corr_matrix=corr,
        noise_stds=noise_stds,
        method_results=methods_dict
    )
    
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 3  # All bands + Top-5 + Adaptive-3
    assert "Selection Method" in df.columns
    assert "Dimensionality Reduction (%)" in df.columns
    assert "Avg Quality Score" in df.columns


def test_classification_benchmark_synthetic():
    cube, gt, meta = generate_synthetic_cube(height=32, width=32, bands=20, seed=42)
    
    # Run classification with Random Forest
    res = run_classification_benchmark(
        cube=cube,
        ground_truth=gt,
        selected_bands=[0, 1, 2, 3, 4],
        classifier_type="rf",
        train_ratio=0.30
    )
    
    assert "overall_accuracy" in res
    assert 0.0 <= res["overall_accuracy"] <= 1.0
    assert "confusion_matrix" in res
    assert res["n_features"] == 5
    assert res["train_time_s"] >= 0.0
