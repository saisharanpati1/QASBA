"""
Multi-Format Assessment Report Generator for QASBA.

Provides:
1. Per-band metrics and selection status export to CSV.
2. Full experiment metadata, scores, and explanations export to JSON.
3. Publication-style PDF Summary Report generation (via fpdf2) with embedded plots.
"""

from pathlib import Path
from typing import Dict, Any, List, Optional
import json
import pandas as pd
import numpy as np
from fpdf import FPDF


def export_csv_report(
    quality_scores: List[float],
    snr_list: List[float],
    noise_stds: List[float],
    entropies: List[float],
    variances: List[float],
    redundancy_scores: List[float],
    selected_indices: List[int],
    explanations_selected: Dict[int, str],
    explanations_rejected: Dict[int, str],
    wavelengths: Optional[List[float]],
    output_path: str
) -> str:
    """
    Export comprehensive per-band metrics and explanations to CSV.
    """
    b = len(quality_scores)
    rows = []
    sel_set = set(selected_indices)

    for i in range(b):
        wl = wavelengths[i] if (wavelengths and i < len(wavelengths)) else None
        is_sel = i in sel_set
        reason = explanations_selected.get(i, "") if is_sel else explanations_rejected.get(i, "")

        rows.append({
            "Band_Index": i,
            "Wavelength_nm": wl if wl is not None else "N/A",
            "Quality_Score": round(quality_scores[i], 4),
            "Estimated_SNR_dB": round(snr_list[i], 2),
            "Noise_Std_Dev": round(noise_stds[i], 5),
            "Shannon_Entropy_bits": round(entropies[i], 4),
            "Spatial_Variance": round(variances[i], 6),
            "Redundancy_Score": round(redundancy_scores[i], 4),
            "Status": "Selected" if is_sel else "Rejected",
            "Decision_Reason": reason
        })

    df = pd.DataFrame(rows)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def export_json_report(
    metadata: Dict[str, Any],
    selection_results: Dict[str, Any],
    quality_summary: Dict[str, Any],
    comparison_df: Optional[pd.DataFrame],
    output_path: str
) -> str:
    """
    Export complete experimental configuration, metadata, and results to JSON.
    """
    data = {
        "dataset_metadata": metadata,
        "quality_assessment_summary": quality_summary,
        "selection_results": {
            "method": selection_results.get("method"),
            "target_k": selection_results.get("target_k"),
            "final_k": selection_results.get("final_k"),
            "reduction_ratio_pct": selection_results.get("reduction_ratio"),
            "selected_indices": selection_results.get("selected_indices"),
            "mean_selected_correlation": selection_results.get("mean_selected_correlation"),
            "average_selected_quality": selection_results.get("average_selected_quality"),
            "explanations_selected": selection_results.get("explanations_selected"),
            "explanations_rejected": selection_results.get("explanations_rejected")
        },
        "comparative_benchmarks": comparison_df.to_dict(orient="records") if comparison_df is not None else []
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
    return output_path


class QASBAReportPDF(FPDF):
    """Custom academic PDF report generator for QASBA."""
    def header(self):
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(30, 60, 110)
        self.cell(0, 8, "QASBA - Quality-Aware Spectral Band Assessment Report", border=False, ln=True, align="C")
        self.set_font("Helvetica", "I", 9)
        self.set_text_color(120, 120, 120)
        self.cell(0, 5, "Adaptive Multi/Hyperspectral Image Analysis System", border=False, ln=True, align="C")
        self.line(10, 24, 200, 24)
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}} | Academic B.Tech & RIO Internship Project", align="C")


def generate_pdf_report(
    metadata_dict: Dict[str, Any],
    selection_results: Dict[str, Any],
    summary_plot_path: Optional[str],
    comparison_df: Optional[pd.DataFrame],
    output_path: str
) -> str:
    """
    Generate an academic PDF summary report.
    """
    pdf = QASBAReportPDF(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # 1. Section: Dataset Profile
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(40, 40, 40)
    pdf.cell(0, 8, "1. Dataset Metadata & Provenance", ln=True)
    
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(60, 60, 60)
    for k, v in metadata_dict.items():
        pdf.cell(50, 5, f"{k}:", border=0)
        pdf.cell(0, 5, f"{v}", border=0, ln=True)
    pdf.ln(4)

    # 2. Section: Selection Results
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(40, 40, 40)
    pdf.cell(0, 8, "2. Adaptive Band Selection Summary", ln=True)
    
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(60, 60, 60)
    k_sel = selection_results.get("final_k", 0)
    red_pct = selection_results.get("reduction_ratio", 0.0)
    mean_corr = selection_results.get("mean_selected_correlation", 0.0)
    avg_q = selection_results.get("average_selected_quality", 0.0)
    sel_bands = selection_results.get("selected_indices", [])

    pdf.cell(60, 5, "Retained Spectral Bands:", border=0)
    pdf.cell(0, 5, f"{k_sel} bands ({red_pct:.1f}% dimensionality reduction)", border=0, ln=True)

    pdf.cell(60, 5, "Average Selected Quality Score:", border=0)
    pdf.cell(0, 5, f"{avg_q:.4f} (out of 1.0000)", border=0, ln=True)

    pdf.cell(60, 5, "Mean Pairwise Redundancy (|r|):", border=0)
    pdf.cell(0, 5, f"{mean_corr:.4f}", border=0, ln=True)

    pdf.cell(60, 5, "Selected Band Indices:", border=0)
    band_str = ", ".join(map(str, sel_bands[:30]))
    if len(sel_bands) > 30:
        band_str += f"... (+{len(sel_bands)-30} more)"
    pdf.multi_cell(0, 5, band_str)
    pdf.ln(3)

    # 3. Section: Comparative Baseline Benchmark
    if comparison_df is not None and not comparison_df.empty:
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(40, 40, 40)
        pdf.cell(0, 8, "3. Comparative Strategy Benchmark", ln=True)

        # Table Header
        pdf.set_font("Helvetica", "B", 8)
        pdf.set_fill_color(230, 235, 245)
        pdf.cell(50, 6, "Method", border=1, fill=True)
        pdf.cell(25, 6, "Bands", border=1, fill=True, align="C")
        pdf.cell(30, 6, "Reduction %", border=1, fill=True, align="C")
        pdf.cell(30, 6, "Avg Quality", border=1, fill=True, align="C")
        pdf.cell(35, 6, "Redundancy (|r|)", border=1, fill=True, align="C")
        pdf.ln(6)

        # Table Rows
        pdf.set_font("Helvetica", "", 8)
        for _, row in comparison_df.iterrows():
            m_name = str(row["Selection Method"])
            if len(m_name) > 28:
                m_name = m_name[:25] + "..."
            pdf.cell(50, 5, m_name, border=1)
            pdf.cell(25, 5, str(row["Selected Bands"]), border=1, align="C")
            pdf.cell(30, 5, f"{row['Dimensionality Reduction (%)']:.1f}%", border=1, align="C")
            pdf.cell(30, 5, f"{row['Avg Quality Score']:.4f}", border=1, align="C")
            pdf.cell(35, 5, f"{row['Mean Inter-Band Redundancy (|r|)']:.4f}", border=1, align="C")
            pdf.ln(5)
        pdf.ln(4)

    # 4. Embedded Visualizations
    if summary_plot_path and Path(summary_plot_path).is_file():
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(40, 40, 40)
        pdf.cell(0, 8, "4. Assessment Diagnostic Charts", ln=True)
        # Embed image centered
        pdf.image(summary_plot_path, x=15, w=180)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    pdf.output(output_path)
    return output_path
