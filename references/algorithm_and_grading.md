# HEL Algorithm Formulation, Grade A/B/C Criteria, and Troubleshooting

## 1. Haar Log-Space Box–Cox Normal Core

Given positive analyte measurements $X_1, \dots, X_N > 0$, define $U_i = \ln(X_i)$ with Haar Jacobian $dU = dX/X$. Parameterize the healthy core by $\theta_0 = (m_0, \eta_0, \lambda)$ with $s_0 = e^{\eta_0} > 0$ and physiological skewness $\lambda \in [0, 1]$:

$$f_{\theta_0, U}(u) = \frac{1}{\sqrt{2\pi}\,s_0 Z(\theta_0)} \exp\!\left(-\frac{(T_\lambda(e^{u-m_0}))^2}{2s_0^2}\right) e^{\lambda(u-m_0)},$$

where $T_\lambda(y) = (y^\lambda - 1)/\lambda$ ($T_0(y) = \ln y$) and $Z(\theta_0) = \Phi(1/[\lambda s_0])$. Quantiles in concentration space follow:

$$Q_p(\theta_0) = \exp\!\left(m_0 + \frac{1}{\lambda}\ln\!\left[1 + \lambda s_0 \Phi^{-1}\!\left(\Phi(-a) + p\Phi(a)\right)\right]\right), \qquad a = \frac{1}{\lambda s_0}.$$

## 2. Parsimonious Bilateral Wing Deconvolution

HEL compares two models at pilot $\gamma = 0.50$:
- **Clean Core (`C`, 3 parameters):** $m_\Theta(u) = f_{\theta_0, U}(u)$
- **Bilateral Wing-Deconvolved (`C+RL`, 9 parameters):**

$$m_\Theta(u) = \pi_0 f_{\theta_0, U}(u) + \pi_R \phi(u; \mu_R, s_R^2) + \pi_L \phi(u; \mu_L, s_L^2), \qquad \pi_0 + \pi_R + \pi_L = 1,$$

with gap-enforced wing centers $\mu_R = m_0 + (1.6 + e^{g_R})s_0$ and $\mu_L = m_0 - (1.6 + e^{g_L})s_0$. `C+RL` is selected only when $L_{0.50}(\mathrm{C}) - L_{0.50}(\mathrm{C+RL}) \ge \max(0.0012, 2.5\ln N / N)$ and $\pi_R + \pi_L \ge 0.04$.

## 3. Sub-Density γ-Divergence and Closed-Form Profiling

Matching the unnormalized healthy sub-density $\pi_{\mathrm{tot}} m_\Theta(u) \approx g_U(u)$ avoids the scale-inflation bias of standard density power divergence (DPD/$\beta$-divergence) when $\pi_{\mathrm{tot}} < 1$:

$$\mathcal{D}_\gamma(g_U, \pi_{\mathrm{tot}} m_\Theta) = \frac{1}{1+\gamma}\pi_{\mathrm{tot}}^{1+\gamma} B_\gamma(\Theta) - \frac{1}{\gamma}\pi_{\mathrm{tot}}^\gamma A_\gamma(\Theta) + C(g_U).$$

Setting $\partial\mathcal{D}_\gamma / \partial\pi_{\mathrm{tot}} = 0$ yields the exact closed-form profiling solution and scale-invariant objective:

$$\hat{\pi}_{\mathrm{tot}}(\Theta) = \min\!\left(1, \frac{\hat{A}_\gamma(\Theta)}{B_\gamma(\Theta)}\right), \qquad L_\gamma(\Theta) = -\frac{1}{\gamma}\ln \hat{A}_\gamma(\Theta) + \frac{1}{1+\gamma}\ln B_\gamma(\Theta),$$

where $\hat{A}_\gamma(\Theta) = N^{-1}\sum_{i=1}^N m_\Theta(u_i)^\gamma$ and $B_\gamma(\Theta) = \int m_\Theta(u)^{1+\gamma}\,du$ (41-point Gauss–Hermite quadrature for `C`; 420-point trapezoidal grid quadrature for `C+RL`).

## 4. Homotopy Path Selection & Zero-Bootstrap Sandwich Variance

Along $\Gamma = \{0.25, 0.35, 0.50, 0.65, 0.85, 1.05, 1.25\}$, the full-parameter sandwich covariance and delta-method limit covariance are:

$$\hat{\Sigma}_\Theta = \frac{1}{N}\hat{H}_\gamma^{-1}\hat{K}_\gamma\hat{H}_\gamma^{-\top}, \qquad \hat{\Sigma}_\psi = G\hat{\Sigma}_{\theta_0}G^\top.$$

The optimal $\gamma^* \le \gamma_{\mathrm{anc}}$ minimizes the Warwick–Jones AMSE criterion combining drift from the flattest plateau anchor $\gamma_{\mathrm{anc}} \in [0.50, 1.05]$ and sandwich variance. The union of the 95% sandwich CI and the observed plateau range across $\Gamma_{\mathrm{rob}} = [0.35, 1.05]$ yields each limit's total uncertainty interval (`TUI`).

## 5. Exact Hierarchical Grade A / B / C Decision Criteria

Each reference limit (`LRL` and `URL`) is evaluated independently using worst-case hierarchical logic:
- **Grade C (Active Rejection):** if **any** Grade C trigger occurs.
- **Grade B (Targeted Review):** if no Grade C trigger occurs, and **any** Grade B trigger occurs.
- **Grade A (Direct Adoption):** if neither Grade B nor Grade C is triggered.

| Diagnostic Metric | Grade B (Review) Trigger | Grade C (Active Rejection) Trigger |
| --- | --- | --- |
| Valid homotopy path points | — | `< 4` valid points |
| Plateau stability ($\Gamma_{\mathrm{rob}}$) | — | No plateau ($\max(\mathrm{DBR}) > 0.375$ or `< 3` points) |
| Drift-to-RIs ratio (`DBR`) | `> 0.20` | `> 0.375` |
| Precision-to-RIs ratio (`PBR = 1.96 × SE / SD_RIs`) | `> 0.20` | `> 0.375` |
| Central core purity (`Q25–Q75`) | `< 90%` | `< 78%` |
| Envelope violation index (`EVI`) | `> 3%` | `> 8%` |
| Local boundary contamination (`BCI`: LRL `Q01–Q10`; URL `Q90–Q99`) | `> 25%` | `> 55%`, or `> 45%` with `DBR > 0.20` |
| Wing intrusion into core mode | `> 10%` | `> 25%` |
| Effective healthy fraction ($\hat{\pi}_0$) | — | `< 32%` |
| Skewness VIF (`VIF_λ`) | `> 25.0` | — |

## 6. Direct-RIs Bias Ratio Comparison

When `--ref-lrl` and `--ref-url` are provided:

$$\mathrm{BR}_{\mathrm{LRL}} = \frac{\widehat{\mathrm{LRL}} - \mathrm{LRL}_{\mathrm{ref}}}{\mathrm{SD}_{\mathrm{RIs}}}, \qquad \mathrm{BR}_{\mathrm{URL}} = \frac{\widehat{\mathrm{URL}} - \mathrm{URL}_{\mathrm{ref}}}{\mathrm{SD}_{\mathrm{RIs}}}, \qquad \mathrm{SD}_{\mathrm{RIs}} = \frac{\mathrm{URL}_{\mathrm{ref}} - \mathrm{LRL}_{\mathrm{ref}}}{3.92}.$$

`|\mathrm{BR}| < 0.375` denotes acceptable clinical equivalence; `|\mathrm{BR}| < 0.25` denotes strict equivalence.

## 7. Known Limitations & Troubleshooting

- **Extreme skewness (CV ≈ 70%, e.g., `refineR::testcase5`):** Right-wing absorber can occasionally over-trim the natural upper tail. Always inspect panel (A) of the diagnostic plot and compare `pi0` and `grade_url`.
- **Central narrow spikes (S6) & pathological mode replacement (S9):** High-density narrow pathological peaks can attract γ-divergence; inspect histograms and pre-stratify by clinical department (`--stratify-dept`) whenever feasible.
- **Small sample sizes (`N < 500`, e.g., ICU/ED):** Analytical `PBR` naturally expands and flags underpowered limits as Grade C; `fit_hel` requires at least `N ≥ 50` positive observations.
- **Chinese font rendering / headless plotting:** `analyze_hel.py` forces `matplotlib.use("Agg")` and safely handles non-ASCII labels in stdout/Excel while keeping figure labels in publication English to avoid missing-glyph boxes on Linux/macOS servers.
