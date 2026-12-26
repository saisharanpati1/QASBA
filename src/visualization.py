"""
Interactive and Static Visualization Module for QASBA.

Provides publication-quality Plotly (interactive for Streamlit) and Matplotlib
(static for PDF / PNG export) visualization utilities:
1. Estimated SNR curve across spectral bands
2. Noise level distribution curve
3. Shannon Entropy & Spatial Variance dual-axis plot
4. Overall Quality Score ranking and band distribution
5. Inter-band Pearson correlation matrix heatmap
6. Before vs After spectral subset selection comparisons
7. Supervised classification confusion matrix heatmap
8. RGB / False-Color spatial composite rendering
"""

from typing import List, Optional, Tuple, Dict, Any
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless thread safety
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px


def plot_snr_plotly(
    snr_list: List[float],
    selected_indices: Optional[List[int]] = None,
    wavelengths: Optional[List[float]] = None
) -> go.Figure:
    """Plotly interactive line chart of Estimated SNR across spectral bands."""
    b = len(snr_list)
    x_vals = wavelengths if (wavelengths and len(wavelengths) == b) else list(range(b))
    x_title = "Wavelength (nm)" if (wavelengths and len(wavelengths) == b) else "Spectral Band Index"

    fig = go.Figure()
    
    # All bands line
    fig.add_trace(go.Scatter(
        x=x_vals,
        y=snr_list,
        mode="lines+markers",
        name="All Bands SNR (dB)",
        line=dict(color="#1f77b4", width=2),
        marker=dict(size=4)
    ))

    # Highlight selected bands
    if selected_indices:
        sel_x = [x_vals[i] for i in selected_indices if i < len(x_vals)]
        sel_y = [snr_list[i] for i in selected_indices if i < len(snr_list)]
        fig.add_trace(go.Scatter(
            x=sel_x,
            y=sel_y,
            mode="markers",
            name="Selected Bands",
            marker=dict(color="#2ca02c", size=9, symbol="diamond")
        ))

    # Zero / reference line
    fig.add_hline(y=0.0, line_dash="dash", line_color="red", opacity=0.5, annotation_text="0 dB Threshold")

    fig.update_layout(
        title="Estimated Signal-to-Noise Ratio (SNR) Across Spectral Bands",
        xaxis_title=x_title,
        yaxis_title="Estimated SNR (dB)",
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig


def plot_noise_plotly(
    noise_stds: List[float],
    selected_indices: Optional[List[int]] = None,
    wavelengths: Optional[List[float]] = None
) -> go.Figure:
    """Plotly interactive curve of Estimated Noise Standard Deviation."""
    b = len(noise_stds)
    x_vals = wavelengths if (wavelengths and len(wavelengths) == b) else list(range(b))
    x_title = "Wavelength (nm)" if (wavelengths and len(wavelengths) == b) else "Spectral Band Index"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_vals,
        y=noise_stds,
        mode="lines+markers",
        name="Noise Std Dev (sigma_n)",
        line=dict(color="#d62728", width=2),
        marker=dict(size=4)
    ))

    if selected_indices:
        sel_x = [x_vals[i] for i in selected_indices if i < len(x_vals)]
        sel_y = [noise_stds[i] for i in selected_indices if i < len(noise_stds)]
        fig.add_trace(go.Scatter(
            x=sel_x,
            y=sel_y,
            mode="markers",
            name="Selected Bands",
            marker=dict(color="#2ca02c", size=9, symbol="diamond")
        ))

    fig.update_layout(
        title="Estimated Spatial Noise Level Across Spectral Bands",
        xaxis_title=x_title,
        yaxis_title="Estimated Noise Std Dev (sigma_n)",
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig


def plot_entropy_variance_plotly(
    entropies: List[float],
    variances: List[float],
    wavelengths: Optional[List[float]] = None
) -> go.Figure:
    """Dual-axis interactive plot of Shannon Entropy and Spatial Variance."""
    b = len(entropies)
    x_vals = wavelengths if (wavelengths and len(wavelengths) == b) else list(range(b))
    x_title = "Wavelength (nm)" if (wavelengths and len(wavelengths) == b) else "Spectral Band Index"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_vals,
        y=entropies,
        name="Entropy (bits)",
        line=dict(color="#9467bd", width=2)
    ))
    fig.add_trace(go.Scatter(
        x=x_vals,
        y=variances,
        name="Variance",
        yaxis="y2",
        line=dict(color="#ff7f0e", width=2, dash="dot")
    ))

    fig.update_layout(
        title="Information Content: Shannon Entropy vs Spatial Variance",
        xaxis_title=x_title,
        yaxis=dict(
            title=dict(text="Shannon Entropy (bits)", font=dict(color="#9467bd"))
        ),
        yaxis2=dict(
            title=dict(text="Spatial Variance", font=dict(color="#ff7f0e")),
            overlaying="y",
            side="right"
        ),
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig


def plot_quality_scores_plotly(
    quality_scores: List[float],
    selected_indices: Optional[List[int]] = None,
    wavelengths: Optional[List[float]] = None
) -> go.Figure:
    """Plotly interactive visualization of overall band quality score."""
    b = len(quality_scores)
    x_vals = wavelengths if (wavelengths and len(wavelengths) == b) else list(range(b))
    x_title = "Wavelength (nm)" if (wavelengths and len(wavelengths) == b) else "Spectral Band Index"

    colors = ["#2ca02c" if (selected_indices and i in selected_indices) else "#aec7e8" for i in range(b)]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=x_vals,
        y=quality_scores,
        marker_color=colors,
        name="Quality Score"
    ))

    fig.update_layout(
        title="Overall Quality Score per Spectral Band (Green = Selected)",
        xaxis_title=x_title,
        yaxis_title="Quality Score [0.0, 1.0]",
        yaxis_range=[0.0, 1.05],
        template="plotly_white",
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig


def plot_qasba_comparison_plotly(
    quality_scores: List[float],
    selected_indices: Optional[List[int]] = None,
    wavelengths: Optional[List[float]] = None,
    snr_list: Optional[List[float]] = None
) -> Tuple[go.Figure, go.Figure]:
    """
    Build side-by-side Plotly figures comparing:
    1. Without QASBA: All spectral bands (unfiltered full spectrum)
    2. With QASBA: Adaptive QASBA-selected spectral subset

    Both figures share the same x-axis range, bar width, and y-axis scale [0, 1.05]
    for direct visual comparison.
    """
    b = len(quality_scores)
    if b == 0:
        empty_without = go.Figure().update_layout(
            title="Without QASBA (All Bands)",
            template="plotly_white"
        )
        empty_with = go.Figure().update_layout(
            title="With QASBA (Selected Subset)",
            template="plotly_white"
        )
        return empty_without, empty_with

    has_wavelengths = bool(wavelengths and len(wavelengths) == b)
    x_vals = list(wavelengths) if has_wavelengths else list(range(b))
    x_title = "Wavelength (nm)" if has_wavelengths else "Spectral Band Index"
    has_snr = bool(snr_list and len(snr_list) == b)

    # Consistent axis range and bar width across both charts
    if b > 1:
        sorted_x = np.sort(np.asarray(x_vals, dtype=float))
        diffs = np.diff(sorted_x)
        positive_diffs = diffs[diffs > 0]
        step = float(np.median(positive_diffs)) if len(positive_diffs) > 0 else 1.0
        bar_width = step * 0.75
        x_range = [float(sorted_x[0]) - step * 0.7, float(sorted_x[-1]) + step * 0.7]
    else:
        bar_width = 0.6
        x_range = [float(x_vals[0]) - 1.0, float(x_vals[0]) + 1.0]

    def _build_hover_text(indices: List[int]) -> List[str]:
        texts = []
        for i in indices:
            wl_part = f" ({wavelengths[i]:.1f} nm)" if has_wavelengths else ""
            snr_part = f"<br>SNR: {snr_list[i]:.2f} dB" if has_snr else ""
            texts.append(f"Band {i}{wl_part}<br>Quality: {quality_scores[i]:.4f}{snr_part}")
        return texts

    all_indices = list(range(b))
    mean_all_q = float(np.mean(quality_scores))

    # Figure 1: Without QASBA (Full Spectrum)
    fig_without = go.Figure()
    fig_without.add_trace(go.Bar(
        x=x_vals,
        y=quality_scores,
        width=bar_width,
        marker_color="#64748b",
        name=f"All Bands ({b})",
        text=_build_hover_text(all_indices),
        hovertemplate="%{text}<extra>Without QASBA</extra>"
    ))
    fig_without.add_hline(
        y=mean_all_q,
        line_dash="dash",
        line_color="#334155",
        line_width=1.5,
        annotation_text=f"Mean: {mean_all_q:.3f}",
        annotation_position="top right"
    )
    fig_without.update_layout(
        title=f"Without QASBA — Full Spectrum ({b} Bands)",
        xaxis_title=x_title,
        yaxis_title="Quality Score [0.0, 1.0]",
        xaxis_range=x_range,
        yaxis_range=[0.0, 1.05],
        template="plotly_white",
        margin=dict(l=40, r=25, t=55, b=45),
        showlegend=False
    )

    # Figure 2: With QASBA (Adaptive Selected Subset)
    valid_selected = sorted({int(i) for i in (selected_indices or []) if 0 <= int(i) < b})
    fig_with = go.Figure()
    if valid_selected:
        sel_x = [x_vals[i] for i in valid_selected]
        sel_y = [quality_scores[i] for i in valid_selected]
        mean_sel_q = float(np.mean(sel_y))
        fig_with.add_trace(go.Bar(
            x=sel_x,
            y=sel_y,
            width=bar_width,
            marker_color="#16a34a",
            name=f"QASBA Selected ({len(valid_selected)})",
            text=_build_hover_text(valid_selected),
            hovertemplate="%{text}<extra>With QASBA</extra>"
        ))
        fig_with.add_hline(
            y=mean_sel_q,
            line_dash="dash",
            line_color="#15803d",
            line_width=1.5,
            annotation_text=f"Mean: {mean_sel_q:.3f}",
            annotation_position="top right"
        )
    else:
        fig_with.add_annotation(
            text="No bands selected",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14, color="#64748b")
        )

    removed_count = b - len(valid_selected)
    fig_with.update_layout(
        title=f"With QASBA — Selected Subset ({len(valid_selected)} Bands, {removed_count} Removed)",
        xaxis_title=x_title,
        yaxis_title="Quality Score [0.0, 1.0]",
        xaxis_range=x_range,
        yaxis_range=[0.0, 1.05],
        template="plotly_white",
        margin=dict(l=40, r=25, t=55, b=45),
        showlegend=False
    )

    return fig_without, fig_with


def plot_correlation_heatmap_plotly(
    corr_matrix: np.ndarray,
    selected_indices: Optional[List[int]] = None
) -> go.Figure:
    """Plotly interactive heatmap of pairwise Pearson inter-band correlations."""
    b = corr_matrix.shape[0]
    
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix,
        x=list(range(b)),
        y=list(range(b)),
        colorscale="RdBu_r",
        zmin=-1.0,
        zmax=1.0,
        colorbar=dict(title="Pearson r")
    ))

    fig.update_layout(
        title="Inter-Band Correlation Matrix Heatmap",
        xaxis_title="Spectral Band Index",
        yaxis_title="Spectral Band Index",
        width=600,
        height=600,
        template="plotly_white",
        yaxis_autorange="reversed"
    )
    return fig


def plot_comparison_bar_plotly(comparison_df) -> go.Figure:
    """Plotly bar chart comparing band counts and average quality across selection algorithms."""
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=comparison_df["Selection Method"],
        y=comparison_df["Selected Bands"],
        name="Retained Bands",
        marker_color="#1f77b4"
    ))
    fig.add_trace(go.Bar(
        x=comparison_df["Selection Method"],
        y=comparison_df["Avg Quality Score"] * 100.0,
        name="Avg Quality Score (x100)",
        marker_color="#2ca02c"
    ))

    fig.update_layout(
        title="Comparison of Spectral Band Selection Strategies",
        barmode="group",
        yaxis_title="Count / Quality (%)",
        template="plotly_white",
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig


def plot_confusion_matrix_plotly(cm: np.ndarray, class_labels: List[Any]) -> go.Figure:
    """Plotly interactive Confusion Matrix heatmap."""
    labels_str = [str(c) for c in class_labels]
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=labels_str,
        y=labels_str,
        colorscale="Blues",
        colorbar=dict(title="Sample Count"),
        text=cm,
        texttemplate="%{text}",
        textfont={"size": 12}
    ))

    fig.update_layout(
        title="Classification Confusion Matrix",
        xaxis_title="Predicted Class",
        yaxis_title="True Class",
        template="plotly_white",
        yaxis_autorange="reversed",
        width=500,
        height=500
    )
    return fig


def save_static_summary_plot(
    snr_list: List[float],
    noise_stds: List[float],
    quality_scores: List[float],
    corr_matrix: np.ndarray,
    selected_indices: List[int],
    output_path: str
) -> str:
    """
    Generate and save a publication-ready 4-panel Matplotlib figure for reports.
    
    Panels:
    1. Estimated SNR curve with selected bands highlighted
    2. Estimated Noise standard deviation
    3. Overall Quality Score distribution
    4. Inter-Band Pearson correlation matrix heatmap
    """
    b = len(quality_scores)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("QASBA - Spectral Band Quality & Selection Assessment", fontsize=16, fontweight="bold")

    # Panel 1: SNR
    ax1 = axes[0, 0]
    ax1.plot(range(b), snr_list, color="#1f77b4", label="All Bands")
    if selected_indices:
        ax1.scatter(selected_indices, [snr_list[i] for i in selected_indices], color="#2ca02c", zorder=5, label="Selected Bands")
    ax1.axhline(0, color="red", linestyle="--", alpha=0.6, label="0 dB")
    ax1.set_title("Estimated Signal-to-Noise Ratio (dB)")
    ax1.set_xlabel("Spectral Band Index")
    ax1.set_ylabel("SNR (dB)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best")

    # Panel 2: Noise Level
    ax2 = axes[0, 1]
    ax2.plot(range(b), noise_stds, color="#d62728", label="Noise Std (sigma_n)")
    if selected_indices:
        ax2.scatter(selected_indices, [noise_stds[i] for i in selected_indices], color="#2ca02c", zorder=5)
    ax2.set_title("Estimated Spatial Noise Level")
    ax2.set_xlabel("Spectral Band Index")
    ax2.set_ylabel("sigma_n")
    ax2.grid(True, alpha=0.3)

    # Panel 3: Quality Scores
    ax3 = axes[1, 0]
    bar_colors = ["#2ca02c" if i in selected_indices else "#aec7e8" for i in range(b)]
    ax3.bar(range(b), quality_scores, color=bar_colors)
    ax3.set_title("Overall Quality Score (Green = Retained)")
    ax3.set_xlabel("Spectral Band Index")
    ax3.set_ylabel("Quality Score [0, 1]")
    ax3.set_ylim([0, 1.05])
    ax3.grid(True, alpha=0.3)

    # Panel 4: Correlation Heatmap
    ax4 = axes[1, 1]
    im = ax4.imshow(corr_matrix, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    ax4.set_title("Inter-Band Pearson Correlation")
    ax4.set_xlabel("Band Index")
    ax4.set_ylabel("Band Index")
    fig.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path
