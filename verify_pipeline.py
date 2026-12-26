"""
End-to-End Pipeline Verification Script for QASBA.
Executes complete assessment, selection, evaluation, and report generation workflow.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_dataset
from src.preprocessing import clean_cube, detect_constant_bands
from src.noise_estimation import estimate_cube_noise
from src.snr_estimation import estimate_cube_snr
from src.quality_metrics import compute_cube_quality_metrics
from src.redundancy_analysis import compute_correlation_matrix, compute_per_band_redundancy_score
from src.quality_scoring import QualityWeights, calculate_band_quality_scores
from src.adaptive_selection import adaptive_greedy_selection, topk_quality_selection, uniform_spacing_selection
from src.evaluation import compare_selection_methods, run_classification_benchmark
from src.visualization import save_static_summary_plot
from src.report_generator import export_csv_report, export_json_report, generate_pdf_report


def run_verification():
    print("[1/6] Loading sample dataset...")
    npz_path = PROJECT_ROOT / "datasets" / "sample_data" / "synthetic_benchmark_60b.npz"
    cube, meta = load_dataset(npz_path)
    print(f"      Loaded: {meta.name} ({meta.height}x{meta.width}x{meta.bands})")

    print("[2/6] Running quality metrics and noise estimation...")
    cleaned, stats = clean_cube(cube)
    constant_bands = detect_constant_bands(cleaned)
    noise_res = estimate_cube_noise(cleaned, method="laplacian_mad")
    snr_res = estimate_cube_snr(cleaned, noise_stds=noise_res["noise_stds"], method="variance_based")
    info_res = compute_cube_quality_metrics(cleaned)
    corr_matrix = compute_correlation_matrix(cleaned)
    redundancy_scores = compute_per_band_redundancy_score(corr_matrix)

    weights = QualityWeights(0.35, 0.25, 0.25, 0.15)
    score_res = calculate_band_quality_scores(
        snr_list=snr_res["snr_db_per_band"],
        entropy_list=info_res["entropies"],
        noise_list=noise_res["noise_stds"],
        redundancy_list=redundancy_scores,
        weights=weights,
        constant_bands=constant_bands
    )
    print(f"      Mean SNR: {np.mean(snr_res['snr_db_per_band']):.2f} dB, Mean Quality: {np.mean(score_res['quality_scores']):.4f}")

    print("[3/6] Running adaptive greedy selection...")
    sel_res = adaptive_greedy_selection(
        quality_scores=score_res["quality_scores"],
        corr_matrix=corr_matrix,
        target_k=12,
        max_correlation_threshold=0.85,
        min_quality_threshold=0.10,
        snr_list=snr_res["snr_db_per_band"]
    )
    print(f"      Selected {len(sel_res['selected_indices'])} bands: {sel_res['selected_indices']}")

    print("[4/6] Running comparative evaluation & classifier benchmark...")
    topk_res = topk_quality_selection(score_res["quality_scores"], corr_matrix, target_k=12)
    uniform_res = uniform_spacing_selection(score_res["quality_scores"], corr_matrix, target_k=12)

    comp_df = compare_selection_methods(
        quality_scores=score_res["quality_scores"],
        corr_matrix=corr_matrix,
        noise_stds=noise_res["noise_stds"],
        method_results={
            "Top-K Quality": topk_res["selected_indices"],
            "Uniform Sampling": uniform_res["selected_indices"],
            "QASBA Adaptive": sel_res["selected_indices"]
        }
    )

    clf_res = run_classification_benchmark(
        cube=cube,
        ground_truth=meta.ground_truth,
        selected_bands=sel_res["selected_indices"],
        classifier_type="rf",
        train_ratio=0.30
    )
    print(f"      Downstream Classification Accuracy: {clf_res['overall_accuracy'] * 100:.2f}% (Macro F1: {clf_res['macro_f1']:.4f})")

    print("[5/6] Generating reports and diagnostic plots...")
    out_rep_dir = PROJECT_ROOT / "outputs" / "reports"
    out_plot_dir = PROJECT_ROOT / "outputs" / "plots"
    out_rep_dir.mkdir(parents=True, exist_ok=True)
    out_plot_dir.mkdir(parents=True, exist_ok=True)

    csv_out = str(out_rep_dir / "sample_verification_metrics.csv")
    json_out = str(out_rep_dir / "sample_verification_report.json")
    pdf_out = str(out_rep_dir / "sample_verification_report.pdf")
    plot_out = str(out_plot_dir / "sample_verification_plot.png")

    export_csv_report(
        quality_scores=score_res["quality_scores"],
        snr_list=snr_res["snr_db_per_band"],
        noise_stds=noise_res["noise_stds"],
        entropies=info_res["entropies"],
        variances=info_res["variances"],
        redundancy_scores=redundancy_scores,
        selected_indices=sel_res["selected_indices"],
        explanations_selected=sel_res["explanations_selected"],
        explanations_rejected=sel_res["explanations_rejected"],
        wavelengths=meta.wavelengths,
        output_path=csv_out
    )

    export_json_report(
        metadata=meta.to_dict(),
        selection_results=sel_res,
        quality_summary={
            "mean_snr": float(np.mean(snr_res["snr_db_per_band"])),
            "mean_quality": float(np.mean(score_res["quality_scores"]))
        },
        comparison_df=comp_df,
        output_path=json_out
    )

    save_static_summary_plot(
        snr_list=snr_res["snr_db_per_band"],
        noise_stds=noise_res["noise_stds"],
        quality_scores=score_res["quality_scores"],
        corr_matrix=corr_matrix,
        selected_indices=sel_res["selected_indices"],
        output_path=plot_out
    )

    generate_pdf_report(
        metadata_dict=meta.to_dict(),
        selection_results=sel_res,
        summary_plot_path=plot_out,
        comparison_df=comp_df,
        output_path=pdf_out
    )

    print("[6/6] Verifying file existence...")
    assert Path(csv_out).is_file(), "CSV report missing"
    assert Path(json_out).is_file(), "JSON report missing"
    assert Path(pdf_out).is_file(), "PDF report missing"
    assert Path(plot_out).is_file(), "Plot image missing"
    print(f"      CSV Size:  {Path(csv_out).stat().st_size} bytes")
    print(f"      JSON Size: {Path(json_out).stat().st_size} bytes")
    print(f"      PDF Size:  {Path(pdf_out).stat().st_size} bytes")
    print(f"      PNG Size:  {Path(plot_out).stat().st_size} bytes")

    print("\n[ALL CHECKS PASSED] Complete QASBA end-to-end pipeline verified successfully!")


if __name__ == "__main__":
    run_verification()
