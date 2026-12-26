# QASBA: Test Documentation & Verification Matrix

**Project:** Quality-Aware Spectral Band Assessment (QASBA)  
**Test Harness:** Pytest 9.2.0 | Python 3.14.7 | Platform: Windows x64  
**Status:** 33 / 33 Unit Tests PASSED (100% Pass Rate)

---

## 1. Test Suite Architecture

The test suite is partitioned into five specialized modules in the `tests/` directory:

| Test Module | Primary Scope | Tests Count | Status |
|:---|:---|:---:|:---:|
| `test_data_loader.py` | Multi-format parsing (.npy, .npz, .mat, .tif), shape transpositions, error handling | 8 | PASSED |
| `test_quality_metrics.py` | Noise estimation, SNR estimation, Shannon entropy, constant/dead bands, NaN handling | 7 | PASSED |
| `test_redundancy.py` | Correlation symmetry, range $[-1, 1]$, identical bands, cluster detection | 4 | PASSED |
| `test_selection.py` | Greedy selection, quota enforcement, threshold rejection, explainability, multi-dimension | 12 | PASSED |
| `test_evaluation.py` | Multi-method comparison table, supervised classification benchmarks (RF/SVM) | 2 | PASSED |
| **Total** | | **33** | **PASSED (100%)** |

---

## 2. Key Edge Cases Tested

### 2.1 Constant & Dead Spectral Bands
- **Condition:** Sensor failure where a spectral band has uniform radiance / zero variance across all pixels.
- **Verification:**
  - `estimate_noise_laplacian_mad` returns `0.0` without zero-division error.
  - `calculate_entropy` returns `0.0` bits.
  - `calculate_variance` returns `0.0` (with numerical epsilon protection against floating-point roundoff).
  - `detect_constant_bands` identifies dead band indices.
  - `calculate_band_quality_scores` forces dead band score to `0.0`.

### 2.2 NaN and Infinite Values
- **Condition:** Incomplete sensor downlink or invalid division producing `NaN`, `+Inf`, `-Inf`.
- **Verification:** `clean_cube` detects all non-finite entries, reports an audit count, and imputes with band median.

### 2.3 Highly Correlated / Duplicate Bands
- **Condition:** Two identical or contiguous bands with $|r| \ge 0.98$.
- **Verification:**
  - First band with higher quality is selected.
  - Second band is rejected with explicit reason: `"Rejected: Redundant with already selected Band X (Pairwise |r| = 0.98 >= threshold 0.85)"`.

### 2.4 Arbitrary Tensor Dimensions
- **Condition:** Non-square spatial scenes (e.g. $610 \times 340$, $145 \times 145$, $32 \times 48$) and variable band counts ($8$, $30$, $50$, $60$, $224$).
- **Verification:** All algorithms dynamically adapt to $(H, W, B)$ without hardcoded constants.

---

## 3. Academic Viva Examination Preparation (Q&A)

### Q1: Why not select bands based purely on highest variance or entropy?
**Answer:** While variance and Shannon entropy quantify intensity spread and disorder, **additive stochastic noise directly inflates both variance and entropy**. A severely corrupted, uncalibrated band will often display artificially elevated variance and entropy. QASBA balances entropy against noise estimation and estimated SNR to avoid selecting noisy bands.

### Q2: How does QASBA estimate noise without a clean ground-truth reference image?
**Answer:** Real-world satellite and airborne hyperspectral cubes lack clean ground-truth images. QASBA applies **Immerkaer's 3x3 Laplacian residual filter** ($\sum M_{ij} = 0$) which eliminates low-frequency spatial scene structures (smooth gradients, uniform areas) and isolates high-frequency noise. Applying the **Median Absolute Deviation (MAD)** on the convolution residual ensures the noise scale estimate remains robust against sharp boundary edges.

### Q3: What is the computational complexity of QASBA?
**Answer:**
- Preprocessing & Noise: $\mathcal{O}(H \cdot W \cdot B)$ (linear in pixel count).
- Pearson Correlation Matrix: $\mathcal{O}(H \cdot W \cdot B + B^2)$ using vectorized matrix products.
- Greedy Selection: $\mathcal{O}(B \log B + K \cdot B)$ where $K \ll B$.
Total execution time is under 1 second for standard benchmark cubes (e.g. $64 \times 64 \times 60$).
