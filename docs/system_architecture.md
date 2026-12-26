# QASBA: System Architecture and Modular Design

**Project:** Quality-Aware Spectral Band Assessment (QASBA) for Adaptive Multi/Hyperspectral Image Analysis  
**Program:** B.Tech Computer Science Major Project & RIO Research Internship  
**Version:** 1.0.0 (Production / Viva Ready)

---

## 1. High-Level Architecture Overview

QASBA adopts an asynchronous, decoupled, multi-tiered architecture designed for reproducible academic research and interactive web-based experimentation.

```mermaid
flowchart TD
    subgraph Ingestion["Tier 1: Multi-Format Data Ingestion"]
        A[File Upload / Datasets] --> B{Format Parser}
        B -->|NumPy| C[.npy / .npz]
        B -->|MATLAB| D[.mat v4/v6/v7/v7.3]
        B -->|GeoTIFF| E[.tif / .tiff]
        B -->|ENVI| F[.hdr + Binary]
        B -->|Benchmark Generator| G[Physics-Based Synthetic Cube]
    end

    subgraph Preprocessing["Tier 2: Sanitization & Preprocessing"]
        C & D & E & F & G --> H[clean_cube: NaN / Inf Imputation]
        H --> I[detect_constant_bands: Zero-Variance Flagging]
        I --> J[Standardize Shape to H x W x B]
    end

    subgraph QualityEngine["Tier 3: Quality & Redundancy Engine"]
        J --> K[Noise Estimation: Laplacian MAD / Local Diff]
        J --> L[SNR Estimation: Variance-Based / Mean-to-Noise]
        J --> M[Information Metrics: Shannon Entropy & Variance]
        J --> N[Redundancy Engine: Pearson Correlation Matrix]
        
        K & L & M & N --> O[Multi-Criteria Quality Scoring Function]
    end

    subgraph SelectionEngine["Tier 4: Adaptive Spectral Selection"]
        O --> P[QASBA Adaptive Greedy Selection]
        O --> Q[Quality-Only Top-K Ranking]
        O --> R[Uniform Spectral Sampling]
    end

    subgraph Presentation["Tier 5: Evaluation & Delivery"]
        P & Q & R --> S[Comparative Benchmark Table]
        P --> T[Downstream Classification: RF / SVM on GT]
        P & O --> U[Streamlit Interactive Dashboard]
        P & O --> V[Report Generator: CSV, JSON, Publication PDF]
    end
```

---

## 2. Component Decomposition

### 2.1 Ingestion Tier (`src/data_loader.py` & `src/synthetic_data.py`)
- **Responsibility:** Ingest arbitrary multi/hyperspectral image files without hardcoded spatial or spectral assumptions.
- **Data Standardization:** Automatically reshapes arbitrary dimensions into the canonical tensor format $(H, W, B)$ (Height $\times$ Width $\times$ Spectral Bands).
- **Metadata Transparency:** Detects ground-truth arrays and spectral wavelength arrays directly from file metadata. If missing, it explicitly marks them as unavailable rather than fabricating synthetic labels.

### 2.2 Preprocessing Tier (`src/preprocessing.py`)
- **Non-Finite Value Handling:** Replaces `NaN`, `+Inf`, and `-Inf` with band-wise median or zero with an audit count.
- **Dead/Constant Band Detection:** Identifies unilluminated, dead, or saturated detector channels ($\text{Var}(b) \le \epsilon$) to prevent division-by-zero singularities downstream.
- **Dynamic Normalization:** Provides global Min-Max, Per-Band Min-Max, and Z-score standardization.

### 2.3 Quality Assessment Engine (`src/noise_estimation.py`, `src/snr_estimation.py`, `src/quality_metrics.py`)
- **Blind Noise Estimation:** Utilizes Immerkaer's Laplacian spatial high-pass filter coupled with Median Absolute Deviation (MAD) to isolate high-frequency sensor noise independent of spatial scene boundaries.
- **Signal-to-Noise Ratio (SNR):** Implements reference-free variance-based SNR (dB) and optical Mean-to-Noise Ratio (MNR). Provides reference-based SNR calculation when clean ground truth is available.
- **Information Content:** Computes Shannon entropy (bits) and spatial gradient energy (Sobel edge magnitude).

### 2.4 Redundancy Engine (`src/redundancy_analysis.py`)
- **Pearson Inter-Band Correlation:** Computes the symmetric $B \times B$ correlation matrix $R$.
- **Cluster & Redundancy Profiling:** Identifies all band pairs exceeding threshold $\tau_{\text{corr}}$ and groups them into connected redundancy clusters.
- **Independence Metric:** Computes per-band mean correlation penalty against remaining channels.

### 2.5 Multi-Criteria Scoring & Selection (`src/quality_scoring.py` & `src/adaptive_selection.py`)
- **Scoring Function:** Combines normalized SNR, Shannon entropy, noise cleanliness $(1 - \widetilde{\sigma}_n)$, and independence $(1 - \widetilde{\text{Red}})$ using user-configurable weights.
- **Adaptive Selection:** Employs a greedy, quality-ranked selection algorithm that systematically filters out candidates that exceed the redundancy threshold with already selected bands.

### 2.6 Evaluation & Reporting (`src/evaluation.py` & `src/report_generator.py`)
- **Multi-Method Benchmarking:** Compares Full Spectrum, Top-K Quality, Uniform Sampling, and QASBA Adaptive Selection across compression ratio, quality retention, and inter-band redundancy.
- **Supervised Classification:** Trains Random Forest or SVM on ground-truth labeled pixels to measure downstream classification fidelity.
- **Report Generation:** Generates CSV metrics, JSON audit logs, and publication-ready multi-page PDF assessment reports.
