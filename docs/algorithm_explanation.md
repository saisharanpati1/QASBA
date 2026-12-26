# QASBA: Algorithmic Explanations and Mathematical Formulations

**Project:** Quality-Aware Spectral Band Assessment (QASBA)  
**Academic Viva & Implementation Reference**

---

## 1. Robust Blind Noise Estimation

### 1.1 Immerkaer High-Pass Filter with Median Absolute Deviation (MAD)
In hyperspectral remote sensing scenes, true reference imagery is unavailable. Noise estimation must isolate stochastic sensor noise from structural image edges and textures.

QASBA employs **Immerkaer's Laplacian spatial high-pass operator** $M$:

$$M = \begin{bmatrix} 1 & -2 & 1 \\ -2 & 4 & -2 \\ 1 & -2 & 1 \end{bmatrix}$$

The residual image $R$ is obtained via 2D spatial convolution with the spectral band $I_b$:

$$R(x, y) = (I_b * M)(x, y)$$

The kernel $M$ has the following critical properties:
1. $\sum_{i,j} M_{i,j} = 0$: Rejects smooth image gradients and uniform illumination.
2. Kernel Frobenius Norm:
   $$\|M\|_F = \sqrt{\sum_{i,j} M_{i,j}^2} = \sqrt{1 + 4 + 1 + 4 + 16 + 4 + 1 + 4 + 1} = \sqrt{36} = 6.0$$

To ensure edge-robustness and reject outlier boundaries, QASBA applies **Median Absolute Deviation (MAD)** on the residual $R$:

$$\sigma_n = \frac{\text{median}\left(|R - \text{median}(R)|\right)}{0.6745 \cdot \|M\|_F} = \frac{\text{MAD}(R)}{4.047}$$

Where $0.6745 \approx \Phi^{-1}(0.75)$ is the normal consistency scale factor.

---

## 2. Signal-to-Noise Ratio (SNR) Estimation

### 2.1 Reference-Free Variance-Based SNR
For an observed band $I_b$, the total observed spatial variance $\sigma_{\text{obs}}^2$ is the sum of underlying signal variance and additive noise variance:

$$\sigma_{\text{obs}}^2 \approx \sigma_{\text{signal}}^2 + \sigma_n^2$$

Thus, estimated signal variance is:

$$\hat{\sigma}_{\text{signal}}^2 = \max\left(\sigma_{\text{obs}}^2 - \sigma_n^2, \; \epsilon \cdot \sigma_{\text{obs}}^2\right)$$

The Estimated SNR in decibels (dB) is:

$$\text{SNR}_{\text{est}} = 10 \log_{10} \left( \frac{\hat{\sigma}_{\text{signal}}^2}{\sigma_n^2 + \epsilon} \right) \quad (\text{dB})$$

### 2.2 Reference-Based SNR (Ground Truth Available)
When a pristine reference band $I_{\text{ref}}$ is available (e.g. in simulation experiments):

$$\text{SNR}_{\text{ref}} = 10 \log_{10} \left( \frac{\sum_{x,y} I_{\text{ref}}(x,y)^2}{\sum_{x,y} (I_b(x,y) - I_{\text{ref}}(x,y))^2 + \epsilon} \right) \quad (\text{dB})$$

---

## 3. Information Content & Metric Limitations

### 3.1 Shannon Entropy
$$\mathcal{H}(I_b) = - \sum_{k=1}^K p(z_k) \log_2 \left( p(z_k) + \epsilon \right) \quad (\text{bits})$$
where $p(z_k)$ is the empirical probability distribution of intensity bins across the band.

> [!WARNING]
> **Academic Viva Note:** High entropy or variance **does not** automatically indicate high informative quality. Additive Gaussian noise is a maximum entropy random variable; corrupting an image with severe noise increases its entropy and variance. Therefore, entropy must always be counterbalanced by noise and SNR estimates.

---

## 4. Inter-Band Redundancy Analysis

### 4.1 Pearson Correlation Matrix
For bands $B_i$ and $B_j$:

$$r_{i,j} = \frac{\sum_{k=1}^N (B_i(k) - \mu_i)(B_j(k) - \mu_j)}{\sqrt{\sum_{k=1}^N (B_i(k) - \mu_i)^2} \sqrt{\sum_{k=1}^N (B_j(k) - \mu_j)^2}}$$

The per-band redundancy score measures average correlation with all other bands:

$$\text{Redundancy}(b) = \frac{1}{B - 1} \sum_{j \neq b} |r_{b, j}|$$

---

## 5. Multi-Criteria Quality Scoring

Let each metric component be min-max normalized to $[0, 1]$:
- $\widetilde{\text{SNR}}(b) \in [0, 1]$
- $\widetilde{\mathcal{H}}(b) \in [0, 1]$
- Noise cleanliness: $C_n(b) = 1.0 - \widetilde{\sigma}_n(b) \in [0, 1]$
- Information independence: $I_r(b) = 1.0 - \widetilde{\text{Redundancy}}(b) \in [0, 1]$

Given user-defined weights $w_{\text{snr}}, w_{\text{info}}, w_{\text{noise}}, w_{\text{red}} \ge 0$ with $\sum w_i = 1$:

$$\text{QualityScore}(b) = w_{\text{snr}} \widetilde{\text{SNR}}(b) + w_{\text{info}} \widetilde{\mathcal{H}}(b) + w_{\text{noise}} C_n(b) + w_{\text{red}} I_r(b)$$

$$\text{QualityScore}(b) \in [0.0, 1.0]$$

---

## 6. QASBA Adaptive Greedy Selection Algorithm

### Pseudocode
```
Algorithm: QASBA Adaptive Greedy Quality-Redundancy Band Selection
Input:
    QualityScores Q = [q_0, q_1, ..., q_{B-1}]
    CorrelationMatrix R in [-1, 1]^(B x B)
    TargetCount K (or percentage P)
    MaxCorrelationThreshold tau_corr (e.g. 0.85)
    MinQualityThreshold Q_min (e.g. 0.10)
Output:
    SelectedBands S
    ExplanationsSelected E_sel
    ExplanationsRejected E_rej

1. Initialize S = [], Rejected = [], E_sel = {}, E_rej = {}
2. Sort candidate bands descending by Quality:
       Candidates = argsort(-Q)
3. For each band b in Candidates:
       If Q[b] < Q_min:
           Append b to Rejected
           E_rej[b] = "Rejected: Quality score below minimum quality gate."
           Remove b from Candidates

4. For each band b in Candidates:
       If |S| == 0:
           Append b to S
           E_sel[b] = "Selected: Highest overall quality score across spectrum."
           If |S| == K: Break
           Continue

       is_redundant = False
       conflict_band = -1
       For each s in S:
           If |R[b, s]| >= tau_corr:
               is_redundant = True
               conflict_band = s
               Break

       If is_redundant:
           Append b to Rejected
           E_rej[b] = "Rejected: Redundant with already selected Band " + conflict_band
       Else:
           Append b to S
           E_sel[b] = "Selected: High quality and low redundancy with selected set."

       If |S| == K:
           Break

5. If |S| < K:
       For each unselected band b in Candidates:
           Append b to S (threshold relaxation pass)
           E_sel[b] = "Selected (Relaxed): Included to fulfill target band quota K."
           If |S| == K: Break

6. Return S (sorted), E_sel, E_rej
```
