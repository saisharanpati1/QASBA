"""
QASBA: Quality-Aware Spectral Band Assessment for Adaptive Multi/Hyperspectral Image Analysis
Main Streamlit Application Dashboard.

B.Tech Major Project & RIO Internship Academic Demonstration System.
"""

from pathlib import Path
import sys
import os
import time

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px

from src.data_loader import load_dataset, DatasetMetadata, DataLoaderError
from src.synthetic_data import generate_synthetic_cube
from src.preprocessing import clean_cube, normalize_cube, detect_constant_bands
from src.band_extraction import extract_band, create_rgb_composite, get_pixel_spectrum, compute_class_mean_signatures
from src.noise_estimation import estimate_cube_noise
from src.snr_estimation import estimate_cube_snr
from src.quality_metrics import compute_cube_quality_metrics
from src.redundancy_analysis import compute_correlation_matrix, identify_redundant_pairs, find_redundancy_clusters, compute_per_band_redundancy_score
from src.quality_scoring import QualityWeights, calculate_band_quality_scores
from src.adaptive_selection import adaptive_greedy_selection, topk_quality_selection, uniform_spacing_selection
from src.evaluation import compare_selection_methods, run_classification_benchmark
from src.visualization import (
    plot_snr_plotly, plot_noise_plotly, plot_entropy_variance_plotly,
    plot_quality_scores_plotly, plot_qasba_comparison_plotly, plot_correlation_heatmap_plotly,
    plot_comparison_bar_plotly, plot_confusion_matrix_plotly, save_static_summary_plot
)
from src.report_generator import export_csv_report, export_json_report, generate_pdf_report


# Page Configuration
st.set_page_config(
    page_title="QASBA – Spectral Band Assessment & Selection",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e3a8a;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #475569;
        margin-bottom: 1.2rem;
    }
    .metric-card {
        background-color: #f8fafc;
        border-radius: 8px;
        padding: 12px 16px;
        border-left: 4px solid #2563eb;
        margin-bottom: 10px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 16px;
        border-radius: 6px;
    }
</style>
""", unsafe_allow_html=True)


# Initialize Session State
if "cube" not in st.session_state:
    st.session_state.cube = None
if "ground_truth" not in st.session_state:
    st.session_state.ground_truth = None
if "metadata" not in st.session_state:
    st.session_state.metadata = None
if "assessment_results" not in st.session_state:
    st.session_state.assessment_results = None
if "selection_results" not in st.session_state:
    st.session_state.selection_results = None


# Cached Processing Functions
@st.cache_data(show_spinner=False)
def run_full_quality_assessment(
    cube: np.ndarray,
    noise_method: str = "laplacian_mad",
    snr_method: str = "variance_based",
    w_snr: float = 0.35,
    w_info: float = 0.25,
    w_noise: float = 0.25,
    w_red: float = 0.15
):
    """Execute complete quality metrics and scoring pipeline."""
    t0 = time.time()
    
    # 1. Clean & Constant Band Detection
    cleaned_cube, clean_stats = clean_cube(cube)
    constant_bands = detect_constant_bands(cleaned_cube)
    
    # 2. Noise Estimation
    noise_res = estimate_cube_noise(cleaned_cube, method=noise_method)
    noise_stds = noise_res["noise_stds"]
    
    # 3. SNR Estimation
    snr_res = estimate_cube_snr(cleaned_cube, noise_stds=noise_stds, method=snr_method)
    snr_list = snr_res["snr_db_per_band"]
    
    # 4. Information Metrics (Entropy & Variance)
    info_res = compute_cube_quality_metrics(cleaned_cube)
    entropies = info_res["entropies"]
    variances = info_res["variances"]
    gradient_energies = info_res["gradient_energies"]
    
    # 5. Redundancy & Correlation Analysis
    corr_matrix = compute_correlation_matrix(cleaned_cube)
    redundancy_scores = compute_per_band_redundancy_score(corr_matrix)
    
    # 6. Multi-Criteria Quality Scoring
    weights = QualityWeights(w_snr, w_info, w_noise, w_red)
    score_res = calculate_band_quality_scores(
        snr_list=snr_list,
        entropy_list=entropies,
        noise_list=noise_stds,
        redundancy_list=redundancy_scores,
        weights=weights,
        constant_bands=constant_bands
    )
    
    elapsed = time.time() - t0
    
    return {
        "cleaned_cube": cleaned_cube,
        "clean_stats": clean_stats,
        "constant_bands": constant_bands,
        "noise_stds": noise_stds,
        "noise_estimator": noise_method,
        "snr_list": snr_list,
        "snr_method": snr_method,
        "entropies": entropies,
        "variances": variances,
        "gradient_energies": gradient_energies,
        "corr_matrix": corr_matrix,
        "redundancy_scores": redundancy_scores,
        "quality_scores": score_res["quality_scores"],
        "ranked_indices": score_res["ranked_indices"],
        "weights_used": score_res["weights_used"],
        "formula_latex": score_res["formula_latex"],
        "processing_time_s": elapsed
    }


# SIDEBAR: Dataset Controls & Configuration
with st.sidebar:
    st.image("https://raw.githubusercontent.com/FortAwesome/Font-Awesome/master/svgs/solid/satellite.svg", width=48)
    st.title("QASBA Control Center")
    st.caption("v1.0.0 | Academic Research Edition")
    
    st.markdown("---")
    st.subheader("1. Data Source")
    data_source = st.radio(
        "Choose Source:",
        ["Built-in Sample Datasets", "Upload File (.npy, .npz, .mat, .tif)", "Generate Synthetic Cube"],
        index=0
    )

    loaded = False
    
    if data_source == "Built-in Sample Datasets":
        sample_dir = PROJECT_ROOT / "datasets" / "sample_data"
        sample_files = list(sample_dir.glob("*.*")) if sample_dir.exists() else []
        options = {f.name: f for f in sample_files if f.suffix.lower() in [".npy", ".npz", ".mat", ".tif"]}
        
        if options:
            selected_sample = st.selectbox("Select Benchmark Dataset:", list(options.keys()))
            if st.button("Load Dataset", type="primary", use_container_width=True):
                target_path = options[selected_sample]
                try:
                    cube, meta = load_dataset(target_path)
                    st.session_state.cube = cube
                    st.session_state.metadata = meta
                    st.session_state.ground_truth = meta.ground_truth
                    st.session_state.assessment_results = None
                    st.session_state.selection_results = None
                    st.success(f"Loaded {meta.name} successfully!")
                except Exception as e:
                    st.error(f"Error loading dataset: {e}")
        else:
            st.warning("No sample files found. Use 'Generate Synthetic Cube'.")

    elif data_source == "Upload File (.npy, .npz, .mat, .tif)":
        uploaded_file = st.file_uploader(
            "Upload Hyperspectral File",
            type=["npy", "npz", "mat", "tif", "tiff", "hdr"]
        )
        if uploaded_file is not None:
            upload_dir = PROJECT_ROOT / "outputs" / "temp_uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            save_path = upload_dir / uploaded_file.name
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
                
            if st.button("Process Uploaded File", type="primary", use_container_width=True):
                try:
                    cube, meta = load_dataset(save_path)
                    st.session_state.cube = cube
                    st.session_state.metadata = meta
                    st.session_state.ground_truth = meta.ground_truth
                    st.session_state.assessment_results = None
                    st.session_state.selection_results = None
                    st.success(f"Loaded {meta.name} ({meta.bands} bands)")
                except Exception as e:
                    st.error(f"Failed to parse uploaded dataset: {e}")

    else: # Generate Synthetic Cube
        st.markdown("**Synthetic Cube Parameters**")
        syn_h = st.number_input("Spatial Height (px)", min_value=16, max_value=256, value=64, step=16)
        syn_w = st.number_input("Spatial Width (px)", min_value=16, max_value=256, value=64, step=16)
        syn_b = st.number_input("Spectral Bands", min_value=10, max_value=200, value=60, step=10)
        syn_noise = st.slider("Noise Level (sigma)", min_value=0.005, max_value=0.10, value=0.02, step=0.005)
        inject_bad = st.checkbox("Inject Realistic Bad Bands", value=True)
        
        if st.button("Generate Synthetic Cube", type="primary", use_container_width=True):
            cube, gt, meta_dict = generate_synthetic_cube(
                height=syn_h, width=syn_w, bands=syn_b, noise_level=syn_noise, inject_bad_bands=inject_bad
            )
            meta = DatasetMetadata(
                name="Synthetic_Hyperspectral_Benchmark",
                height=syn_h,
                width=syn_w,
                bands=syn_b,
                dtype=str(cube.dtype),
                has_ground_truth=True,
                ground_truth=gt,
                wavelengths=meta_dict["wavelengths"],
                wavelength_unit="nm",
                is_synthetic=True,
                known_bad_bands=meta_dict["known_bad_bands"]
            )
            st.session_state.cube = cube
            st.session_state.metadata = meta
            st.session_state.ground_truth = gt
            st.session_state.assessment_results = None
            st.session_state.selection_results = None
            st.success(f"Generated synthetic cube: {syn_h}x{syn_w}x{syn_b}")

    # If no cube is loaded yet, load default synthetic benchmark automatically
    if st.session_state.cube is None:
        sample_npz = PROJECT_ROOT / "datasets" / "sample_data" / "synthetic_benchmark_60b.npz"
        if sample_npz.exists():
            cube, meta = load_dataset(sample_npz)
            st.session_state.cube = cube
            st.session_state.metadata = meta
            st.session_state.ground_truth = meta.ground_truth
        else:
            cube, gt, meta_dict = generate_synthetic_cube(height=64, width=64, bands=60, seed=42)
            meta = DatasetMetadata(
                name="Synthetic_Hyperspectral_Benchmark",
                height=64,
                width=64,
                bands=60,
                dtype="float32",
                has_ground_truth=True,
                ground_truth=gt,
                wavelengths=meta_dict["wavelengths"],
                wavelength_unit="nm",
                is_synthetic=True,
                known_bad_bands=meta_dict["known_bad_bands"]
            )
            st.session_state.cube = cube
            st.session_state.metadata = meta
            st.session_state.ground_truth = gt

    st.markdown("---")
    st.subheader("2. Quality Score Weights")
    w_snr = st.slider("Estimated SNR Weight", 0.0, 1.0, 0.35, 0.05)
    w_info = st.slider("Information (Entropy) Weight", 0.0, 1.0, 0.25, 0.05)
    w_noise = st.slider("Low Noise Cleanliness Weight", 0.0, 1.0, 0.25, 0.05)
    w_red = st.slider("Redundancy Penalty Weight", 0.0, 1.0, 0.15, 0.05)
    
    st.subheader("3. Algorithms & Estimators")
    noise_estimator = st.selectbox(
        "Noise Estimation Algorithm:",
        ["laplacian_mad", "local_diff", "homogeneous"],
        index=0,
        help="Immerkaer Laplacian residual with MAD is the standard high-frequency spatial noise estimator."
    )
    snr_estimator = st.selectbox(
        "SNR Estimation Model:",
        ["variance_based", "mean_to_noise"],
        index=0
    )


# MAIN APP HEADER
st.markdown('<div class="main-title">🛰️ QASBA – Quality-Aware Spectral Band Assessment</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Adaptive Multi/Hyperspectral Image Analysis, Quality Scoring, Redundancy Removal & Band Selection</div>', unsafe_allow_html=True)

# Run or Retrieve Assessment
cube = st.session_state.cube
meta = st.session_state.metadata
gt = st.session_state.ground_truth

if cube is not None:
    assessment = run_full_quality_assessment(
        cube=cube,
        noise_method=noise_estimator,
        snr_method=snr_estimator,
        w_snr=w_snr,
        w_info=w_info,
        w_noise=w_noise,
        w_red=w_red
    )
    st.session_state.assessment_results = assessment
else:
    st.error("No dataset available. Please load or generate a dataset from the sidebar.")
    st.stop()


# NAVIGATION TABS
tabs = st.tabs([
    "📊 Dashboard",
    "🔍 Dataset Explorer",
    "🎯 Quality Assessment",
    "🔗 Redundancy Analysis",
    "⚡ Adaptive Band Selection",
    "📈 Evaluation & Benchmark",
    "📑 Reports & Exports"
])


# ==========================================
# TAB 1: DASHBOARD
# ==========================================
with tabs[0]:
    st.subheader("System Overview & Assessment Dashboard")
    
    # KPI Metric Cards
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("Total Spectral Bands", f"{meta.bands} bands")
    with c2:
        st.metric("Spatial Dimensions", f"{meta.height} × {meta.width} px")
    with c3:
        avg_snr = np.mean(assessment["snr_list"])
        st.metric("Average SNR", f"{avg_snr:.2f} dB")
    with c4:
        avg_q = np.mean(assessment["quality_scores"])
        st.metric("Mean Quality Score", f"{avg_q:.3f} / 1.000")
    with c5:
        st.metric("Processing Time", f"{assessment['processing_time_s']:.3f} s")

    st.markdown("---")

    # Compute QASBA adaptive selection directly from the active assessment
    # so the dashboard comparison is always populated and up to date.
    default_dash_k = max(1, min(12, meta.bands))
    dashboard_qasba = adaptive_greedy_selection(
        quality_scores=assessment["quality_scores"],
        corr_matrix=assessment["corr_matrix"],
        target_k=default_dash_k,
        max_correlation_threshold=0.85,
        min_quality_threshold=0.10,
        snr_list=assessment["snr_list"]
    )
    dash_selected = dashboard_qasba["selected_indices"]

    # Compute baseline (Without QASBA) vs selected (With QASBA) summary metrics
    abs_corr = np.abs(assessment["corr_matrix"])
    if meta.bands > 1:
        upper_idx = np.triu_indices(meta.bands, k=1)
        mean_all_corr = float(np.mean(abs_corr[upper_idx]))
    else:
        mean_all_corr = 0.0
    mean_sel_corr = dashboard_qasba["mean_selected_correlation"]
    mean_all_snr = float(np.mean(assessment["snr_list"])) if assessment["snr_list"] else 0.0
    mean_sel_snr = float(np.mean([assessment["snr_list"][i] for i in dash_selected])) if dash_selected else 0.0

    # Side-by-side comparison graphs: Without QASBA vs With QASBA
    st.markdown("### Spectral Band Comparison: Without QASBA vs With QASBA")
    fig_without_qasba, fig_with_qasba = plot_qasba_comparison_plotly(
        quality_scores=assessment["quality_scores"],
        selected_indices=dash_selected,
        wavelengths=meta.wavelengths,
        snr_list=assessment["snr_list"]
    )
    cmp_left, cmp_right = st.columns(2)
    with cmp_left:
        st.plotly_chart(fig_without_qasba, use_container_width=True, key="dashboard_without_qasba")
        st.caption(
            f"**Without QASBA:** {meta.bands} bands | "
            f"Avg Quality: {avg_q:.3f} | "
            f"Mean Redundancy (|r|): {mean_all_corr:.3f} | "
            f"Avg SNR: {mean_all_snr:.2f} dB"
        )
    with cmp_right:
        st.plotly_chart(fig_with_qasba, use_container_width=True, key="dashboard_with_qasba")
        st.caption(
            f"**With QASBA:** {dashboard_qasba['final_k']} bands "
            f"({dashboard_qasba['reduction_ratio']:.1f}% reduction) | "
            f"Avg Quality: {dashboard_qasba['average_selected_quality']:.3f} | "
            f"Mean Redundancy (|r|): {mean_sel_corr:.3f} | "
            f"Avg SNR: {mean_sel_snr:.2f} dB"
        )

    st.markdown("---")

    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.markdown("### Quality vs Redundancy Executive Summary")
        fig_q = plot_quality_scores_plotly(
            assessment["quality_scores"],
            selected_indices=dash_selected,
            wavelengths=meta.wavelengths
        )
        st.plotly_chart(fig_q, use_container_width=True, key="dashboard_quality_plot")

    with col_right:
        st.markdown("### Active Dataset Profile")
        profile_df = pd.DataFrame([
            {"Parameter": "Dataset Name", "Value": meta.name},
            {"Parameter": "Synthetic Data", "Value": "Yes (Controlled Benchmark)" if meta.is_synthetic else "No (Real Acquisition)"},
            {"Parameter": "Ground-Truth Labels", "Value": f"Available ({len(np.unique(gt))} classes)" if meta.has_ground_truth else "Not Available"},
            {"Parameter": "Wavelength Calibration", "Value": f"{meta.wavelengths[0]:.1f} - {meta.wavelengths[-1]:.1f} nm" if meta.wavelengths else "Index only"},
            {"Parameter": "Constant / Dead Bands", "Value": f"{len(assessment['constant_bands'])} detected" if assessment['constant_bands'] else "0 (Clean)"},
            {"Parameter": "Noise Estimator", "Value": assessment["noise_estimator"]},
            {"Parameter": "SNR Estimator", "Value": assessment["snr_method"]}
        ])
        st.table(profile_df)


# ==========================================
# TAB 2: DATASET EXPLORER
# ==========================================
with tabs[1]:
    st.subheader("Dataset Exploration & Spectral Signatures")

    exp_col1, exp_col2 = st.columns([1, 1])

    with exp_col1:
        st.markdown("#### Individual Spectral Band Viewer")
        band_to_view = st.slider("Select Band Index to Inspect:", 0, meta.bands - 1, int(meta.bands // 2))
        band_data = extract_band(cube, band_to_view)
        
        cmap = st.selectbox("Colormap:", ["viridis", "plasma", "inferno", "gray", "terrain"], index=0)
        
        fig_b = px.imshow(
            band_data,
            color_continuous_scale=cmap,
            title=f"Band {band_to_view} " + (f"({meta.wavelengths[band_to_view]:.1f} nm)" if meta.wavelengths else "")
        )
        fig_b.update_layout(coloraxis_colorbar=dict(title="Radiance/Reflectance"))
        st.plotly_chart(fig_b, use_container_width=True, key="explorer_single_band")

        # Per-band statistics
        b_min, b_max, b_mean, b_var = float(np.min(band_data)), float(np.max(band_data)), float(np.mean(band_data)), float(np.var(band_data))
        st.caption(f"Min: {b_min:.4f} | Max: {b_max:.4f} | Mean: {b_mean:.4f} | Variance: {b_var:.6f}")

    with exp_col2:
        st.markdown("#### False-Color & True-Color RGB Synthesis")
        comp_type = st.radio(
            "Composite Type:",
            ["true_color (VNIR)", "false_color_cir (NIR-Red-Green)", "swir_nir (SWIR-NIR-Red)"],
            index=0,
            horizontal=True
        )
        c_mode = "true_color" if "true_color" in comp_type else ("false_color_cir" if "cir" in comp_type else "swir_nir")
        rgb_img = create_rgb_composite(cube, wavelengths=meta.wavelengths, composite_type=c_mode)
        
        fig_rgb = px.imshow(rgb_img, title=f"RGB Composite ({c_mode})")
        st.plotly_chart(fig_rgb, use_container_width=True, key="explorer_rgb_composite")

    st.markdown("---")
    st.markdown("#### Pixel Spectral Profile Inspector")
    coord_c1, coord_c2 = st.columns(2)
    with coord_c1:
        py = st.number_input("Pixel Row (Y):", 0, meta.height - 1, meta.height // 2)
    with coord_c2:
        px_coord = st.number_input("Pixel Column (X):", 0, meta.width - 1, meta.width // 2)
        
    pixel_sig = get_pixel_spectrum(cube, py, px_coord)
    x_axis = meta.wavelengths if meta.wavelengths else list(range(meta.bands))
    x_lbl = "Wavelength (nm)" if meta.wavelengths else "Band Index"

    fig_pix = px.line(
        x=x_axis,
        y=pixel_sig,
        labels={"x": x_lbl, "y": "Reflectance / Radiance"},
        title=f"Spectral Signature for Coordinate (Y={py}, X={px_coord})"
    )
    st.plotly_chart(fig_pix, use_container_width=True, key="explorer_pixel_spectrum")

    # Class Mean Signatures if GT exists
    if meta.has_ground_truth and gt is not None:
        st.markdown("#### Mean Spectral Signatures by Land-Cover Class")
        class_sigs = compute_class_mean_signatures(cube, gt)
        if class_sigs:
            fig_cls = px.line()
            for cls_id, sig in class_sigs.items():
                cls_name = meta.class_names[cls_id] if (meta.class_names and cls_id < len(meta.class_names)) else f"Class {cls_id}"
                fig_cls.add_scatter(x=x_axis, y=sig, mode="lines", name=cls_name)
            fig_cls.update_layout(
                title="Class-Averaged Spectral Profiles",
                xaxis_title=x_lbl,
                yaxis_title="Mean Reflectance",
                template="plotly_white"
            )
            st.plotly_chart(fig_cls, use_container_width=True, key="explorer_class_signatures")


# ==========================================
# TAB 3: QUALITY ASSESSMENT
# ==========================================
with tabs[2]:
    st.subheader("Spectral Band Quality Assessment Metrics")
    
    st.info(
        "**Academic Note:** High variance or entropy alone does not inherently mean high quality. "
        "Additive random noise inflates both entropy and variance. QASBA balances estimated SNR, spatial noise cleanliness, "
        "and information content into a unified [0, 1] Quality Score."
    )

    st.markdown(f"**Current Scoring Equation:**")
    st.latex(assessment["formula_latex"])

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        fig_snr = plot_snr_plotly(
            assessment["snr_list"],
            wavelengths=meta.wavelengths
        )
        st.plotly_chart(fig_snr, use_container_width=True, key="qa_snr_distribution")

    with col_m2:
        fig_noise = plot_noise_plotly(
            assessment["noise_stds"],
            wavelengths=meta.wavelengths
        )
        st.plotly_chart(fig_noise, use_container_width=True, key="qa_noise_distribution")

    col_m3, col_m4 = st.columns(2)
    with col_m3:
        fig_info = plot_entropy_variance_plotly(
            assessment["entropies"],
            assessment["variances"],
            wavelengths=meta.wavelengths
        )
        st.plotly_chart(fig_info, use_container_width=True, key="qa_entropy_variance")

    with col_m4:
        fig_qs = plot_quality_scores_plotly(
            assessment["quality_scores"],
            wavelengths=meta.wavelengths
        )
        st.plotly_chart(fig_qs, use_container_width=True, key="qa_quality_scores_bar")

    # Detailed Quality Ranking Table
    st.markdown("#### Spectral Band Quality Ranking Table")
    ranked_indices = assessment["ranked_indices"]
    quality_table = []
    for rank, idx in enumerate(ranked_indices, start=1):
        quality_table.append({
            "Rank": rank,
            "Band Index": idx,
            "Wavelength (nm)": f"{meta.wavelengths[idx]:.1f}" if meta.wavelengths else "N/A",
            "Quality Score": round(assessment["quality_scores"][idx], 4),
            "Estimated SNR (dB)": round(assessment["snr_list"][idx], 2),
            "Noise Std (sigma_n)": round(assessment["noise_stds"][idx], 5),
            "Shannon Entropy (bits)": round(assessment["entropies"][idx], 4),
            "Spatial Variance": round(assessment["variances"][idx], 6),
            "Redundancy Score": round(assessment["redundancy_scores"][idx], 4)
        })
    st.dataframe(pd.DataFrame(quality_table), use_container_width=True, height=300)


# ==========================================
# TAB 4: REDUNDANCY ANALYSIS
# ==========================================
with tabs[3]:
    st.subheader("Inter-Band Redundancy & Correlation Analysis")
    
    corr_c1, corr_c2 = st.columns([3, 2])
    with corr_c1:
        fig_corr = plot_correlation_heatmap_plotly(assessment["corr_matrix"])
        st.plotly_chart(fig_corr, use_container_width=True, key="redundancy_corr_heatmap")

    with corr_c2:
        st.markdown("#### Redundant Band Identification")
        corr_thresh = st.slider("Correlation Redundancy Threshold (|r|):", 0.70, 0.99, 0.85, 0.01)
        redundant_pairs = identify_redundant_pairs(assessment["corr_matrix"], threshold=corr_thresh)
        clusters = find_redundancy_clusters(assessment["corr_matrix"], threshold=corr_thresh)

        st.metric("Highly Correlated Band Pairs", len(redundant_pairs))
        st.metric("Redundancy Clusters (Groups)", len(clusters))

        if redundant_pairs:
            st.markdown(f"**Top Redundant Band Pairs (|r| >= {corr_thresh:.2f}):**")
            top_pairs_df = pd.DataFrame(redundant_pairs[:15])
            st.dataframe(top_pairs_df, use_container_width=True, height=200)

    # Per-band redundancy curve
    st.markdown("#### Per-Band Mean Redundancy Profile")
    x_axis = meta.wavelengths if meta.wavelengths else list(range(meta.bands))
    x_lbl = "Wavelength (nm)" if meta.wavelengths else "Band Index"
    fig_red_curve = px.line(
        x=x_axis,
        y=assessment["redundancy_scores"],
        labels={"x": x_lbl, "y": "Mean Absolute Correlation (|r|)"},
        title="Per-Band Spectral Redundancy (Average Correlation with Remaining Bands)"
    )
    st.plotly_chart(fig_red_curve, use_container_width=True, key="redundancy_mean_profile")


# ==========================================
# TAB 5: ADAPTIVE BAND SELECTION
# ==========================================
with tabs[4]:
    st.subheader("Adaptive Spectral Band Selection Pipeline")

    sel_cfg_col1, sel_cfg_col2, sel_cfg_col3 = st.columns(3)
    
    with sel_cfg_col1:
        sel_mode = st.radio("Selection Target Specification:", ["By Number of Bands (K)", "By Percentage (%)"])
        if sel_mode == "By Number of Bands (K)":
            target_k = st.slider("Target Number of Bands (K):", 1, meta.bands, max(1, min(12, meta.bands)))
            target_pct = None
        else:
            target_pct = st.slider("Target Retention Percentage (%):", 5.0, 100.0, 20.0, 5.0)
            target_k = None

    with sel_cfg_col2:
        max_corr_t = st.slider("Max Allowed Redundancy Threshold (|r|):", 0.50, 0.99, 0.85, 0.05,
                               help="Bands with pairwise correlation >= this threshold with an already selected band will be rejected.")
        min_q_t = st.slider("Minimum Quality Score Gate:", 0.0, 0.50, 0.10, 0.02,
                            help="Bands with overall score below this are rejected due to excessive noise/artifacts.")

    with sel_cfg_col3:
        selection_method = st.selectbox(
            "Selection Algorithm:",
            [
                "Adaptive Greedy Quality-Redundancy (QASBA)",
                "Quality-Only Top-K Ranking",
                "Uniform Spectral Sampling"
            ],
            index=0
        )

    # Execute Selection
    if selection_method == "Quality-Only Top-K Ranking":
        k_val = target_k if target_k is not None else int(np.round(meta.bands * (target_pct / 100.0)))
        sel_res = topk_quality_selection(assessment["quality_scores"], assessment["corr_matrix"], target_k=k_val)
        sel_res["explanations_selected"] = {i: f"Selected: Ranked among Top-{k_val} quality scores." for i in sel_res["selected_indices"]}
        sel_res["explanations_rejected"] = {i: "Rejected: Quality score not high enough for Top-K." for i in range(meta.bands) if i not in sel_res["selected_indices"]}
    elif selection_method == "Uniform Spectral Sampling":
        k_val = target_k if target_k is not None else int(np.round(meta.bands * (target_pct / 100.0)))
        sel_res = uniform_spacing_selection(assessment["quality_scores"], assessment["corr_matrix"], target_k=k_val)
        sel_res["explanations_selected"] = {i: "Selected: Uniform geometric spectral sampling." for i in sel_res["selected_indices"]}
        sel_res["explanations_rejected"] = {i: "Rejected: Excluded by uniform geometric step." for i in range(meta.bands) if i not in sel_res["selected_indices"]}
    else:
        sel_res = adaptive_greedy_selection(
            quality_scores=assessment["quality_scores"],
            corr_matrix=assessment["corr_matrix"],
            target_k=target_k,
            selection_percentage=target_pct,
            max_correlation_threshold=max_corr_t,
            min_quality_threshold=min_q_t,
            snr_list=assessment["snr_list"]
        )

    st.session_state.selection_results = sel_res

    st.markdown("---")
    
    # Results Summary
    k_sel = sel_res["final_k"]
    red_pct = sel_res["reduction_ratio"]
    avg_sel_q = sel_res["average_selected_quality"]
    mean_sel_r = sel_res["mean_selected_correlation"]

    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("Retained Spectral Bands", f"{k_sel} / {meta.bands}")
    sc2.metric("Dimensionality Reduction", f"{red_pct:.1f}%")
    sc3.metric("Avg Selected Quality", f"{avg_sel_q:.4f}")
    sc4.metric("Mean Selected Redundancy", f"{mean_sel_r:.4f}")

    # Display Selected Band Badges
    st.markdown("#### Selected Band Indices")
    st.markdown(" ".join([f"`Band {b_idx}`" for b_idx in sel_res["selected_indices"]]))

    # Decision Explainability Panel
    st.markdown("#### Algorithmic Decision Explainability & Audit Trail")
    exp_tab1, exp_tab2 = st.tabs(["✅ Selected Bands Audit", "❌ Rejected Bands Audit"])
    
    with exp_tab1:
        sel_explain_rows = []
        for b_idx in sel_res["selected_indices"]:
            sel_explain_rows.append({
                "Band Index": b_idx,
                "Wavelength": f"{meta.wavelengths[b_idx]:.1f} nm" if meta.wavelengths else "N/A",
                "Quality Score": round(assessment["quality_scores"][b_idx], 4),
                "Estimated SNR (dB)": round(assessment["snr_list"][b_idx], 2),
                "Selection Justification": sel_res.get("explanations_selected", {}).get(b_idx, "Selected by algorithm")
            })
        st.dataframe(pd.DataFrame(sel_explain_rows), use_container_width=True)

    with exp_tab2:
        rej_explain_rows = []
        for b_idx in range(meta.bands):
            if b_idx not in sel_res["selected_indices"]:
                rej_explain_rows.append({
                    "Band Index": b_idx,
                    "Wavelength": f"{meta.wavelengths[b_idx]:.1f} nm" if meta.wavelengths else "N/A",
                    "Quality Score": round(assessment["quality_scores"][b_idx], 4),
                    "Estimated SNR (dB)": round(assessment["snr_list"][b_idx], 2),
                    "Rejection Reason": sel_res.get("explanations_rejected", {}).get(b_idx, "Quota met")
                })
        st.dataframe(pd.DataFrame(rej_explain_rows), use_container_width=True)

    # Before vs After Visual Comparison
    st.markdown("#### Original Spectrum vs Retained Spectral Subset")
    fig_comp_q = plot_quality_scores_plotly(
        assessment["quality_scores"],
        selected_indices=sel_res["selected_indices"],
        wavelengths=meta.wavelengths
    )
    st.plotly_chart(fig_comp_q, use_container_width=True, key="selection_subset_comparison")


# ==========================================
# TAB 6: EVALUATION & BENCHMARKS
# ==========================================
with tabs[5]:
    st.subheader("Quantitative Evaluation & Comparative Benchmarks")

    # Multi-method Technical Comparison
    st.markdown("#### 1. Selection Strategy Technical Benchmark")
    k_target_bench = sel_res["final_k"] if sel_res else 10
    
    # Run Top-K and Uniform for comparison
    topk_res = topk_quality_selection(assessment["quality_scores"], assessment["corr_matrix"], target_k=k_target_bench)
    uniform_res = uniform_spacing_selection(assessment["quality_scores"], assessment["corr_matrix"], target_k=k_target_bench)
    adaptive_res = sel_res if sel_res else adaptive_greedy_selection(
        assessment["quality_scores"], assessment["corr_matrix"], target_k=k_target_bench
    )

    methods_dict = {
        "Quality-Only Top-K": topk_res["selected_indices"],
        "Uniform Spectral Sampling": uniform_res["selected_indices"],
        "QASBA Adaptive Selection": adaptive_res["selected_indices"]
    }

    comparison_df = compare_selection_methods(
        quality_scores=assessment["quality_scores"],
        corr_matrix=assessment["corr_matrix"],
        noise_stds=assessment["noise_stds"],
        method_results=methods_dict
    )
    st.dataframe(comparison_df, use_container_width=True)

    fig_bar = plot_comparison_bar_plotly(comparison_df)
    st.plotly_chart(fig_bar, use_container_width=True, key="eval_method_comparison_bar")

    # Supervised Classification Experiment (if GT available)
    st.markdown("---")
    st.markdown("#### 2. Downstream Supervised Classification Experiment")
    
    if meta.has_ground_truth and gt is not None:
        st.caption(
            "Empirical evaluation of classification performance comparing full spectrum vs QASBA adaptive subset. "
            "Note: Dimensionality reduction accelerates training and inference; accuracy depends on class spectral separability."
        )
        
        clf_c1, clf_c2, clf_c3 = st.columns(3)
        with clf_c1:
            clf_type = st.selectbox("Classifier Architecture:", ["Random Forest (100 Trees)", "SVM (RBF Kernel)"])
            clf_key = "rf" if "Random" in clf_type else "svm"
        with clf_c2:
            train_pct = st.slider("Training Sample Ratio (%):", 10.0, 50.0, 30.0, 5.0)
        with clf_c3:
            st.write("")
            st.write("")
            run_clf_btn = st.button("Run Classification Benchmark", type="primary")

        if run_clf_btn:
            with st.spinner("Training classifiers and evaluating test set..."):
                try:
                    # Benchmark 1: All Bands
                    res_all = run_classification_benchmark(
                        cube=cube,
                        ground_truth=gt,
                        selected_bands=None,
                        classifier_type=clf_key,
                        train_ratio=(train_pct / 100.0)
                    )
                    
                    # Benchmark 2: QASBA Selected Bands
                    res_sel = run_classification_benchmark(
                        cube=cube,
                        ground_truth=gt,
                        selected_bands=adaptive_res["selected_indices"],
                        classifier_type=clf_key,
                        train_ratio=(train_pct / 100.0)
                    )

                    clf_summary_df = pd.DataFrame([
                        {
                            "Feature Subset": "All Bands (Full Spectrum)",
                            "Features (Bands)": res_all["n_features"],
                            "Overall Accuracy (OA)": f"{res_all['overall_accuracy'] * 100.0:.2f}%",
                            "Macro F1-Score": f"{res_all['macro_f1']:.4f}",
                            "Weighted F1-Score": f"{res_all['weighted_f1']:.4f}",
                            "Train Time (s)": f"{res_all['train_time_s']:.3f} s",
                            "Inference Time (s)": f"{res_all['inference_time_s']:.4f} s"
                        },
                        {
                            "Feature Subset": "QASBA Adaptive Subset",
                            "Features (Bands)": res_sel["n_features"],
                            "Overall Accuracy (OA)": f"{res_sel['overall_accuracy'] * 100.0:.2f}%",
                            "Macro F1-Score": f"{res_sel['macro_f1']:.4f}",
                            "Weighted F1-Score": f"{res_sel['weighted_f1']:.4f}",
                            "Train Time (s)": f"{res_sel['train_time_s']:.3f} s",
                            "Inference Time (s)": f"{res_sel['inference_time_s']:.4f} s"
                        }
                    ])
                    st.table(clf_summary_df)

                    cm_c1, cm_c2 = st.columns(2)
                    with cm_c1:
                        fig_cm_all = plot_confusion_matrix_plotly(res_all["confusion_matrix"], res_all["class_labels"])
                        fig_cm_all.update_layout(title="Confusion Matrix: All Bands")
                        st.plotly_chart(fig_cm_all, use_container_width=True, key="eval_cm_all_bands")
                    with cm_c2:
                        fig_cm_sel = plot_confusion_matrix_plotly(res_sel["confusion_matrix"], res_sel["class_labels"])
                        fig_cm_sel.update_layout(title="Confusion Matrix: QASBA Selected Bands")
                        st.plotly_chart(fig_cm_sel, use_container_width=True, key="eval_cm_selected_bands")

                except Exception as clf_err:
                    st.error(f"Classification benchmark failed: {clf_err}")
    else:
        st.info("Ground-truth class labels are not available for this dataset. Supervised classification requires class labels.")


# ==========================================
# TAB 7: REPORTS & EXPORTS
# ==========================================
with tabs[6]:
    st.subheader("Assessment Reports & Data Exports")

    st.markdown("Download publication-quality reports, machine-readable metrics, and PDF summaries:")

    rep_col1, rep_col2, rep_col3 = st.columns(3)

    out_reports_dir = PROJECT_ROOT / "outputs" / "reports"
    out_plots_dir = PROJECT_ROOT / "outputs" / "plots"
    out_reports_dir.mkdir(parents=True, exist_ok=True)
    out_plots_dir.mkdir(parents=True, exist_ok=True)

    csv_path = str(out_reports_dir / f"{meta.name}_qasba_metrics.csv")
    json_path = str(out_reports_dir / f"{meta.name}_qasba_report.json")
    pdf_path = str(out_reports_dir / f"{meta.name}_qasba_summary.pdf")
    plot_path = str(out_plots_dir / f"{meta.name}_diagnostic_plot.png")

    # Generate CSV
    export_csv_report(
        quality_scores=assessment["quality_scores"],
        snr_list=assessment["snr_list"],
        noise_stds=assessment["noise_stds"],
        entropies=assessment["entropies"],
        variances=assessment["variances"],
        redundancy_scores=assessment["redundancy_scores"],
        selected_indices=sel_res["selected_indices"],
        explanations_selected=sel_res.get("explanations_selected", {}),
        explanations_rejected=sel_res.get("explanations_rejected", {}),
        wavelengths=meta.wavelengths,
        output_path=csv_path
    )

    # Generate JSON
    export_json_report(
        metadata=meta.to_dict(),
        selection_results=sel_res,
        quality_summary={
            "mean_snr_db": float(np.mean(assessment["snr_list"])),
            "mean_quality_score": float(np.mean(assessment["quality_scores"])),
            "mean_noise_std": float(np.mean(assessment["noise_stds"])),
            "constant_bands": assessment["constant_bands"]
        },
        comparison_df=comparison_df,
        output_path=json_path
    )

    # Generate Diagnostic Plot
    save_static_summary_plot(
        snr_list=assessment["snr_list"],
        noise_stds=assessment["noise_stds"],
        quality_scores=assessment["quality_scores"],
        corr_matrix=assessment["corr_matrix"],
        selected_indices=sel_res["selected_indices"],
        output_path=plot_path
    )

    # Generate PDF Report
    generate_pdf_report(
        metadata_dict=meta.to_dict(),
        selection_results=sel_res,
        summary_plot_path=plot_path,
        comparison_df=comparison_df,
        output_path=pdf_path
    )

    with rep_col1:
        st.markdown("#### 📄 CSV Metrics Table")
        st.caption("Per-band quality scores, noise, SNR, entropy, status, and explanations.")
        with open(csv_path, "rb") as f:
            st.download_button(
                label="⬇️ Download CSV Report",
                data=f,
                file_name=f"{meta.name}_qasba_metrics.csv",
                mime="text/csv",
                use_container_width=True
            )

    with rep_col2:
        st.markdown("#### 📦 JSON Assessment Log")
        st.caption("Machine-readable configuration, weights, audit trail, and scores.")
        with open(json_path, "rb") as f:
            st.download_button(
                label="⬇️ Download JSON Log",
                data=f,
                file_name=f"{meta.name}_qasba_report.json",
                mime="application/json",
                use_container_width=True
            )

    with rep_col3:
        st.markdown("#### 📑 Academic PDF Summary")
        st.caption("Formatted PDF report with metadata, strategy benchmarks, and diagnostic plots.")
        with open(pdf_path, "rb") as f:
            st.download_button(
                label="⬇️ Download PDF Report",
                data=f,
                file_name=f"{meta.name}_qasba_summary.pdf",
                mime="application/pdf",
                use_container_width=True
            )

    st.markdown("---")
    st.markdown("#### Generated Diagnostic Chart Preview")
    st.image(plot_path, caption=f"Assessment Diagnostic Summary: {meta.name}", use_container_width=True)
