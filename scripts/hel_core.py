"""
HEL: Haar-space Envelope-checked γ-Likelihood Algorithm
for Robust Indirect Reference Interval Estimation with Explainable Reliability.

Core model in Haar log-space U = ln(X):
    g_U(u) = pi_tot * m_Theta(u) + (1 - pi_tot) * h_out(u),     h_out(u) >= 0
    m_Theta(u) = pi_0 * f_{theta_0, U}(u)
               + pi_R * phi(u; mu_R, s_R^2)
               + pi_L * phi(u; mu_L, s_L^2)

where:
  - f_{theta_0, U} is the orthogonalized 3-parameter Box-Cox Normal healthy core
    theta_0 = (m_0, eta_0, lam), s_0 = exp(eta_0), lam in [0.0, 1.0].
  - Optional smooth bilateral wing absorbers phi_R, phi_L absorb shoulder-overlapping
    pathology with separation mu_R = m_0 + (1.6 + e^{g_R}) s_0,
    mu_L = m_0 - (1.6 + e^{g_L}) s_0, core dominance floor pi_0 >= 0.30,
    gentle core-mode intrusion protection, and empirical-tail boundary guard
    preventing phantom wings in empty space.
  - Scale-invariant γ-divergence analytically profiles out unmodeled extreme
    contamination (1 - pi_tot), yielding pi_tot_hat = min(1, A_gamma / B_gamma)
    and effective healthy fraction pi_0_eff = pi_tot_hat * pi_0.
  - Parsimonious model selection chooses Clean Core ("C", 3 params) vs
    Bilateral Wing-Deconvolved ("C+RL", 9 params) at pilot γ = 0.50.
  - Outward homotopy γ-continuation path across [0.25, ..., 1.25] + plateau-anchored
    Warwick-Jones AMSE selects γ*.
  - Full-parameter Sandwich variance + Delta method produces zero-bootstrap analytical
    95% CIs and VIF_lam, paired with a 4D asymmetric clinical reliability certificate.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy import optimize, stats

_SQRT_2PI = math.sqrt(2.0 * math.pi)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_INV_SQRT_2PI = 1.0 / _SQRT_2PI


def _log_norm_cdf(a: float) -> float:
    return float(stats.norm.logcdf(a))


def _norm_cdf(a: float) -> float:
    return float(stats.norm.cdf(a))


def _norm_ppf(p: float) -> float:
    return float(stats.norm.ppf(np.clip(p, 1e-12, 1.0 - 1e-12)))


def _inv_mills_ratio(a: float) -> float:
    if a > 10.0:
        return 0.0
    if a < -30.0:
        return -a
    log_phi = -0.5 * a * a - _LOG_SQRT_2PI
    val = log_phi - _log_norm_cdf(a)
    if val < -700.0:
        return 0.0
    return float(math.exp(val))


def _norm_pdf(u: np.ndarray, mu: float, sd: float) -> np.ndarray:
    z = (u - mu) / sd
    return np.exp(-0.5 * np.clip(z * z, 0.0, 700.0)) * (_INV_SQRT_2PI / sd)


def boxcox_haar_log_pdf(
    u: np.ndarray, m_u: float, eta: float, lam: float
) -> np.ndarray:
    s_u = math.exp(eta)
    delta = u - m_u
    if abs(lam) > 1e-7:
        x = lam * delta
        x_clipped = np.clip(x, -50.0, 50.0)
        z = np.expm1(x_clipped) / (lam * s_u)
        log_Z = _log_norm_cdf(1.0 / (abs(lam) * s_u))
        log_p = -_LOG_SQRT_2PI - eta - log_Z - 0.5 * z * z + x
        overflow = np.abs(x) > 50.0
        if np.any(overflow):
            log_p = np.where(overflow, -1e6, log_p)
        return log_p
    z = delta / s_u
    return -_LOG_SQRT_2PI - eta - 0.5 * z * z


def boxcox_haar_quantile(m_u: float, s_u: float, lam: float, p: float) -> float:
    if abs(lam) > 1e-7:
        r = lam * s_u
        a = 1.0 / abs(r)
        Z = _norm_cdf(a)
        p_trunc = (_norm_cdf(-a) + p * Z) if lam > 0.0 else (p * Z)
        z_p = _norm_ppf(p_trunc)
        base = 1.0 + r * z_p
        if base <= 1e-12:
            return float("nan")
        u_p = m_u + math.log(base) / lam
    else:
        u_p = m_u + s_u * _norm_ppf(p)
    if u_p > 700.0:
        return float("inf")
    if u_p < -700.0:
        return 0.0
    return float(math.exp(u_p))


def boxcox_haar_score(
    u: np.ndarray, m_u: float, eta: float, lam: float
) -> np.ndarray:
    s_u = math.exp(eta)
    delta = u - m_u
    out = np.empty((u.shape[0], 3), dtype=np.float64)
    if abs(lam) > 1e-7:
        x = np.clip(lam * delta, -50.0, 50.0)
        ex = np.exp(x)
        z = np.expm1(x) / (lam * s_u)
        a = 1.0 / (abs(lam) * s_u)
        imr = _inv_mills_ratio(a)
        dlogZ_deta = -imr * a
        dlogZ_dlam = -imr * (a / lam)
        small = np.abs(x) < 1e-3
        dz_dlam = np.empty_like(delta)
        if np.any(small):
            xs = x[small]
            ds = delta[small]
            dz_dlam[small] = (ds * ds / s_u) * (
                0.5 + xs / 3.0 + (xs * xs) / 8.0 + (xs * xs * xs) / 30.0
            )
        if np.any(~small):
            xl = x[~small]
            exl = ex[~small]
            dz_dlam[~small] = (xl * exl - np.expm1(xl)) / (lam * lam * s_u)
        out[:, 0] = z * (ex / s_u) - lam
        out[:, 1] = -1.0 - dlogZ_deta + z * z
        out[:, 2] = -dlogZ_dlam - z * dz_dlam + delta
    else:
        z = delta / s_u
        dz_dlam = 0.5 * delta * delta / s_u
        out[:, 0] = z / s_u
        out[:, 1] = -1.0 + z * z
        out[:, 2] = -z * dz_dlam + delta
    return out


def half_sample_mode(x_sorted: np.ndarray) -> float:
    arr = x_sorted
    while arr.size > 3:
        m = int(math.ceil(arr.size / 2.0))
        widths = arr[m - 1 :] - arr[: arr.size - m + 1]
        idx = int(np.argmin(widths))
        arr = arr[idx : idx + m]
    if arr.size == 1:
        return float(arr[0])
    if arr.size == 2:
        return float(0.5 * (arr[0] + arr[1]))
    d1, d2 = arr[1] - arr[0], arr[2] - arr[1]
    if d1 < d2:
        return float(0.5 * (arr[0] + arr[1]))
    if d2 < d1:
        return float(0.5 * (arr[1] + arr[2]))
    return float(arr[1])


def shortest_half_width(x_sorted: np.ndarray) -> float:
    n = x_sorted.size
    if n < 2:
        return 0.1
    m = max(2, int(math.ceil(n / 2.0)))
    return float(np.min(x_sorted[m - 1 :] - x_sorted[: n - m + 1]))


def compute_b_gamma_and_c_gamma(
    m_u: float,
    eta: float,
    lam: float,
    gamma: float,
    gh_t: np.ndarray,
    gh_w: np.ndarray,
    need_c: bool = False,
) -> Tuple[float, Optional[np.ndarray]]:
    s_u = math.exp(eta)
    sg = math.sqrt(1.0 + gamma)
    if abs(lam) > 1e-7:
        r = lam * s_u
        a = 1.0 / abs(r)
        Z = _norm_cdf(a)
        base = 1.0 + (r / sg) * gh_t
        pos = base > 0.0
        if not np.any(pos):
            return 1e-300, (np.zeros(3) if need_c else None)
        v = np.zeros_like(gh_t)
        v[pos] = gh_w[pos] * (base[pos] ** gamma)
        denom_sum = float(np.sum(v))
        if denom_sum <= 1e-300 or Z <= 1e-300:
            return 1e-300, (np.zeros(3) if need_c else None)
        log_B = (
            -0.5 * gamma * math.log(2.0 * math.pi)
            - gamma * eta
            - 0.5 * math.log(1.0 + gamma)
            - (1.0 + gamma) * math.log(Z)
            + math.log(denom_sum)
        )
        B = math.exp(np.clip(log_B, -700.0, 700.0))
        if not need_c:
            return B, None
        u_nodes = m_u + np.log(base[pos]) / lam
        scores = boxcox_haar_score(u_nodes, m_u, eta, lam)
        c = (v[pos] / denom_sum) @ scores
        return B, c
    log_B = (
        -0.5 * gamma * math.log(2.0 * math.pi)
        - gamma * eta
        - 0.5 * math.log(1.0 + gamma)
    )
    B = math.exp(np.clip(log_B, -700.0, 700.0))
    if not need_c:
        return B, None
    u_nodes = m_u + (s_u / sg) * gh_t
    scores = boxcox_haar_score(u_nodes, m_u, eta, lam)
    return B, gh_w @ scores


def _compress_support(
    u: np.ndarray, max_points: int = 1200, n_bins: int = 900
) -> Tuple[np.ndarray, np.ndarray]:
    n = float(u.size)
    u_uniq, counts = np.unique(u, return_counts=True)
    if u_uniq.size <= max_points:
        return u_uniq.astype(np.float64), counts.astype(np.float64) / n
    edges = np.linspace(float(u.min()), float(u.max()), n_bins + 1)
    hist, _ = np.histogram(u, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    keep = hist > 0
    return centers[keep].astype(np.float64), hist[keep].astype(np.float64) / n


def _safe_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return a @ b


def _grade_single_limit(
    dbr: float,
    pbr: float,
    bci: float,
    core_purity: float,
    evi: float,
    vif_lam: float,
    core_intrusion: float,
    pi0: float,
    n_valid: int,
    has_plateau: bool,
) -> Tuple[str, List[str]]:
    reasons_c: List[str] = []
    reasons_b: List[str] = []

    if n_valid < 4:
        reasons_c.append("Insufficient valid path points (<4)")
    if not has_plateau:
        reasons_c.append("No stable gamma-path plateau")
    if dbr > 0.375:
        reasons_c.append(f"High path drift ratio (DBR={dbr:.3f}>0.375)")
    elif dbr > 0.20:
        reasons_b.append(f"Moderate path drift ratio (DBR={dbr:.3f})")

    if pbr > 0.375:
        reasons_c.append(f"High sampling uncertainty (PBR={pbr:.3f}>0.375)")
    elif pbr > 0.20:
        reasons_b.append(f"Moderate sampling uncertainty (PBR={pbr:.3f})")

    if core_purity < 0.78:
        reasons_c.append(f"Collapsed core purity ({core_purity*100:.1f}%<78%)")
    elif core_purity < 0.90:
        reasons_b.append(f"Moderate core purity ({core_purity*100:.1f}%)")

    if evi > 0.08:
        reasons_c.append(f"Severe envelope violation (EVI={evi*100:.1f}%>8%)")
    elif evi > 0.03:
        reasons_b.append(f"Mild envelope violation (EVI={evi*100:.1f}%)")

    if bci > 0.55:
        reasons_c.append(f"Extreme boundary contamination (BCI={bci*100:.1f}%>55%)")
    elif bci > 0.45 and dbr > 0.20:
        reasons_c.append(f"High BCI with path drift (BCI={bci*100:.1f}%, DBR={dbr:.3f})")
    elif bci > 0.25:
        reasons_b.append(f"Elevated boundary contamination (BCI={bci*100:.1f}%)")

    if core_intrusion > 0.25:
        reasons_c.append(f"Heavy wing intrusion into core ({core_intrusion*100:.1f}%>25%)")
    elif core_intrusion > 0.10:
        reasons_b.append(f"Mild wing intrusion into core ({core_intrusion*100:.1f}%)")

    if pi0 < 0.32:
        reasons_c.append(f"Healthy fraction near identifiability floor (pi0={pi0*100:.1f}%)")

    if vif_lam > 25.0:
        reasons_b.append(f"Weak skewness identifiability (VIF_lam={vif_lam:.1f})")

    if reasons_c:
        return "C", reasons_c + reasons_b
    if reasons_b:
        return "B", reasons_b
    return "A", ["Low drift, intact envelope, pure core, tight sampling CI"]


@dataclass
class HELResult:
    lrl: float
    url: float
    se_lrl: float
    se_url: float
    ci_lrl: Tuple[float, float]
    ci_url: Tuple[float, float]
    tui_lrl: Tuple[float, float]
    tui_url: Tuple[float, float]

    model_type: str
    gamma_star: float
    gamma_anchor: float
    m_u: float
    s_u: float
    lam: float
    pi0: float
    pi0_raw: float
    pi_tot: float
    pi_right: float
    pi_left: float
    core_intrusion: float

    pbr_lrl: float
    pbr_url: float
    dbr_lrl: float
    dbr_url: float
    bci_lrl: float
    bci_url: float
    core_purity: float
    evi: float
    vif_lam: float
    has_plateau: bool
    grade_lrl: str
    grade_url: str
    reasons_lrl: List[str]
    reasons_url: List[str]

    n_obs: int
    n_support: int
    bandwidth_u: float
    runtime_sec: float
    path: List[Dict[str, float]] = field(default_factory=list)
    u_grid: Optional[np.ndarray] = None
    g_kde: Optional[np.ndarray] = None
    g_se: Optional[np.ndarray] = None
    sub_density_conv: Optional[np.ndarray] = None
    sub_density_raw: Optional[np.ndarray] = None
    wing_density_conv: Optional[np.ndarray] = None
    post_healthy: Optional[np.ndarray] = None

    def summary_dict(self) -> Dict[str, object]:
        return {
            "n_obs": self.n_obs,
            "model_type": self.model_type,
            "lrl": round(self.lrl, 4),
            "url": round(self.url, 4),
            "se_lrl": round(self.se_lrl, 4),
            "se_url": round(self.se_url, 4),
            "ci_lrl": [round(self.ci_lrl[0], 4), round(self.ci_lrl[1], 4)],
            "ci_url": [round(self.ci_url[0], 4), round(self.ci_url[1], 4)],
            "tui_lrl": [round(self.tui_lrl[0], 4), round(self.tui_lrl[1], 4)],
            "tui_url": [round(self.tui_url[0], 4), round(self.tui_url[1], 4)],
            "gamma_star": round(self.gamma_star, 3),
            "gamma_anchor": round(self.gamma_anchor, 3),
            "m_u": round(self.m_u, 4),
            "s_u": round(self.s_u, 4),
            "lam": round(self.lam, 4),
            "pi0": round(self.pi0, 4),
            "pi_tot": round(self.pi_tot, 4),
            "pi_right": round(self.pi_right, 4),
            "pi_left": round(self.pi_left, 4),
            "core_intrusion": round(self.core_intrusion, 4),
            "pbr_lrl": round(self.pbr_lrl, 4),
            "pbr_url": round(self.pbr_url, 4),
            "dbr_lrl": round(self.dbr_lrl, 4),
            "dbr_url": round(self.dbr_url, 4),
            "bci_lrl": round(self.bci_lrl, 4),
            "bci_url": round(self.bci_url, 4),
            "core_purity": round(self.core_purity, 4),
            "evi": round(self.evi, 4),
            "vif_lam": round(self.vif_lam, 2),
            "has_plateau": self.has_plateau,
            "grade_lrl": self.grade_lrl,
            "grade_url": self.grade_url,
            "reasons_lrl": self.reasons_lrl,
            "reasons_url": self.reasons_url,
            "runtime_sec": round(self.runtime_sec, 4),
        }


def fit_hel(
    x: np.ndarray,
    alpha: float = 0.05,
    gammas: Optional[np.ndarray] = None,
    gap_min: float = 1.6,
    core_intr_w: float = 0.025,
    lam_pen: float = 1e-4,
    n_gh: int = 41,
    grid_size: int = 420,
    r_max: float = 0.42,
    env_z: float = 1.5,
    compute_diagnostics: bool = True,
) -> HELResult:
    """Fit HEL (Haar-space Envelope-checked γ-Likelihood) to positive 1D lab data."""
    t0 = time.perf_counter()

    x = np.asarray(x, dtype=np.float64).ravel()
    x = x[np.isfinite(x) & (x > 0.0)]
    N = x.size
    if N < 50:
        raise ValueError(f"Need at least 50 positive finite observations, got {N}.")

    u = np.log(x)
    u_sorted = np.sort(u)
    u_uniq, w = _compress_support(u)

    # Scale-free resolution & minimum SD estimate
    u_all_uniq = np.unique(u_sorted)
    if u_all_uniq.size >= 10:
        lo_i = int(0.10 * u_all_uniq.size)
        hi_i = max(lo_i + 2, int(0.90 * u_all_uniq.size))
        diffs = np.diff(u_all_uniq[lo_i:hi_i])
        pos_diffs = diffs[diffs > 0]
        delta_u = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 0.002
    else:
        delta_u = 0.005
    s_min = max(0.008, 2.0 * delta_u)

    # Robust core location & scale (scale-free across tight-CV MCV and wide-CV enzymes)
    m_hsm = half_sample_mode(u_sorted)
    w50 = shortest_half_width(u_sorted)
    q001, q005, q25, q50, q75, q995, q999 = np.percentile(
        u_sorted, [0.1, 0.5, 25.0, 50.0, 75.0, 99.5, 99.9]
    )
    iqr = float(q75 - q25)
    mad = float(np.median(np.abs(u_sorted - q50)))
    s_rob = max(s_min, min(c for c in (w50 / 1.34898, iqr / 1.34898, mad / 0.67449) if c > 0.0))

    # Integration & diagnostic grid covering core + empirical tails
    b = max(0.9 * s_rob * (N ** -0.2), 1.5 * delta_u)
    g_lo = max(float(q001), m_hsm - 8.5 * s_rob)
    g_hi = min(float(q999), m_hsm + 8.5 * s_rob)
    g_lo = min(g_lo, m_hsm - 6.0 * s_rob)
    g_hi = max(g_hi, m_hsm + 6.0 * s_rob)
    u_grid = np.linspace(g_lo, g_hi, grid_size)

    # Empirical KDE on compressed support
    g_kde = np.zeros(grid_size, dtype=np.float64)
    inv_bw = 1.0 / b
    chunk = 500
    for s_idx in range(0, u_uniq.size, chunk):
        u_c = u_uniq[s_idx : s_idx + chunk]
        w_c = w[s_idx : s_idx + chunk]
        diff = (u_grid[:, None] - u_c[None, :]) * inv_bw
        kern = np.exp(-0.5 * np.clip(diff * diff, 0.0, 700.0))
        g_kde += _safe_matmul(kern, w_c) * (_INV_SQRT_2PI * inv_bw)
    g_se = np.sqrt(g_kde / (2.0 * math.sqrt(math.pi) * N * b) + (0.01 / (N * b)) ** 2)
    g_upper = g_kde + env_z * g_se

    # Broad KDE mode (anti-narrow-spike alternative anchor)
    g_broad = np.zeros(grid_size, dtype=np.float64)
    inv_bb = 1.0 / (2.0 * b)
    for s_idx in range(0, u_uniq.size, chunk):
        u_c = u_uniq[s_idx : s_idx + chunk]
        w_c = w[s_idx : s_idx + chunk]
        diff = (u_grid[:, None] - u_c[None, :]) * inv_bb
        kern = np.exp(-0.5 * np.clip(diff * diff, 0.0, 700.0))
        g_broad += _safe_matmul(kern, w_c) * (_INV_SQRT_2PI * inv_bb)
    m_broad = float(u_grid[int(np.argmax(g_broad))])

    # Kernel-matching convolution matrix W_b
    diff_gg = (u_grid[:, None] - u_grid[None, :]) / b
    W_b = np.exp(-0.5 * np.clip(diff_gg * diff_gg, 0.0, 700.0))
    W_b /= np.maximum(W_b.sum(axis=1, keepdims=True), 1e-300)

    # Gauss-Hermite nodes for exact Clean Core C quadrature
    gh_x, gh_wt = hermgauss(n_gh)
    gh_t = math.sqrt(2.0) * gh_x
    gh_w = gh_wt / math.sqrt(math.pi)

    if gammas is None:
        gammas = np.array([0.25, 0.35, 0.50, 0.65, 0.85, 1.05, 1.25], dtype=np.float64)
    else:
        gammas = np.asarray(gammas, dtype=np.float64)

    def _unpack(p: np.ndarray, has_wings: bool):
        m0, eta0, lam = float(p[0]), float(p[1]), float(p[2])
        s0 = math.exp(eta0)
        if not has_wings:
            return m0, eta0, s0, lam, 1.0, 0.0, 0.0, s_rob, 0.0, 0.0, s_rob
        aR, gapR, etaR, aL, gapL, etaL = (float(v) for v in p[3:9])
        muR = m0 + (gap_min + math.exp(np.clip(gapR, -10.0, 5.0))) * s0
        sR = math.exp(etaR)
        muL = m0 - (gap_min + math.exp(np.clip(gapL, -10.0, 5.0))) * s0
        sL = math.exp(etaL)
        mx = max(0.0, aR, aL)
        e0, eR, eL = math.exp(-mx), math.exp(aR - mx), math.exp(aL - mx)
        tot = e0 + eR + eL
        return m0, eta0, s0, lam, e0 / tot, eR / tot, muR, sR, eL / tot, muL, sL

    def _mix_density(u_vals: np.ndarray, p: np.ndarray, has_wings: bool) -> np.ndarray:
        m0, eta0, s0, lam, pi0, piR, muR, sR, piL, muL, sL = _unpack(p, has_wings)
        f0 = np.exp(np.clip(boxcox_haar_log_pdf(u_vals, m0, eta0, lam), -700.0, 50.0))
        if not has_wings:
            return f0
        return pi0 * f0 + piR * _norm_pdf(u_vals, muR, sR) + piL * _norm_pdf(u_vals, muL, sL)

    def _eval_obj(
        p: np.ndarray, gamma: float, has_wings: bool
    ) -> Tuple[float, float, float, float, float]:
        m0, eta0, s0, lam, pi0, piR, muR, sR, piL, muL, sL = _unpack(p, has_wings)
        if abs(lam) * s0 > r_max + 0.05:
            return 1e6 + 1e4 * (abs(lam) * s0 - r_max) ** 2, 1e6, 1e-300, 1e-300, 1.0

        if not has_wings:
            log_f = boxcox_haar_log_pdf(u_uniq, m0, eta0, lam)
            gf = gamma * log_f
            mx = float(np.max(gf))
            sw = float(np.sum(w * np.exp(np.clip(gf - mx, -700.0, 0.0))))
            if sw <= 1e-300:
                return 1e6, 1e6, 1e-300, 1e-300, 0.0
            log_A = mx + math.log(sw)
            A = math.exp(np.clip(log_A, -700.0, 700.0))
            B, _ = compute_b_gamma_and_c_gamma(m0, eta0, lam, gamma, gh_t, gh_w, need_c=False)
            if B <= 1e-300:
                return 1e6, 1e6, A, 1e-300, 0.0
            L_pure = -log_A / gamma + math.log(B) / (1.0 + gamma)
            pen = 0.0
            if abs(lam) * s0 > r_max - 0.02:
                pen += 50.0 * (abs(lam) * s0 - (r_max - 0.02)) ** 2
            return L_pure + pen, L_pure, A, B, 0.0

        mv_u = np.maximum(_mix_density(u_uniq, p, True), 1e-300)
        mv_g = np.maximum(_mix_density(u_grid, p, True), 1e-300)
        A = float(np.sum(w * (mv_u ** gamma)))
        B = float(np.trapezoid(mv_g ** (1.0 + gamma), u_grid))
        if A <= 1e-300 or B <= 1e-300 or not np.isfinite(A) or not np.isfinite(B):
            return 1e6, 1e6, 1e-300, 1e-300, 1.0
        L_pure = -math.log(A) / gamma + math.log(B) / (1.0 + gamma)

        pen = lam_pen * (lam - 0.15) ** 2
        if pi0 < 0.30:
            pen += 5.0 * (0.30 - pi0) ** 2
        # Core-mode intrusion guard
        f0_peak = math.exp(float(boxcox_haar_log_pdf(np.array([m0]), m0, eta0, lam)[0]))
        w_at_m0 = piR * float(_norm_pdf(np.array([m0]), muR, sR)[0]) + piL * float(_norm_pdf(np.array([m0]), muL, sL)[0])
        intr = w_at_m0 / max(pi0 * f0_peak, 1e-8)
        pen += core_intr_w * (intr ** 2)
        # Wing width guard
        if sR > 3.5 * s0:
            pen += 0.5 * (sR / s0 - 3.5) ** 2
        if sL > 3.5 * s0:
            pen += 0.5 * (sL / s0 - 3.5) ** 2
        # Phantom-wing prevention: keep wings anchored within empirical support [q005, q995]
        if muR > q995:
            pen += 10.0 * ((muR - q995) / max(s_rob, 0.02)) ** 2
        if muL < q005:
            pen += 10.0 * ((q005 - muL) / max(s_rob, 0.02)) ** 2
        if abs(lam) * s0 > r_max - 0.02:
            pen += 50.0 * (abs(lam) * s0 - (r_max - 0.02)) ** 2
        return L_pure + pen, L_pure, A, B, intr

    def _bounds(has_wings: bool):
        m_lo = min(m_hsm, m_broad) - 1.3 * s_rob
        m_hi = max(m_hsm, m_broad) + 1.3 * s_rob
        s_lo = max(s_min, 0.35 * s_rob)
        s_hi = max(2.5 * s_rob, 2.0 * s_min)
        bnds = [(m_lo, m_hi), (math.log(s_lo), math.log(s_hi)), (0.0, 1.0)]
        if has_wings:
            w_lo = math.log(max(s_min, 0.40 * s_rob))
            w_hi = math.log(max(3.5 * s_rob, 0.50))
            bnds += [
                (-6.0, 1.0), (-2.5, 2.4), (w_lo, w_hi),
                (-6.0, 1.0), (-2.5, 2.4), (w_lo, w_hi),
            ]
        return bnds

    def _fit_at_gamma(gamma: float, has_wings: bool, x_prev: Optional[np.ndarray] = None):
        bnds = _bounds(has_wings)
        lo_arr = np.array([b[0] for b in bnds], dtype=np.float64)
        hi_arr = np.array([b[1] for b in bnds], dtype=np.float64)
        if x_prev is not None:
            inits = [np.clip(x_prev, lo_arr, hi_arr)]
        else:
            inits = []
            anchors = [(m_hsm, 0.72), (m_hsm, 0.95)]
            if abs(m_broad - m_hsm) > 0.25 * s_rob:
                anchors.append((m_broad, 0.85))
            for m_init, sm in anchors:
                x0 = [m_init, math.log(max(s_min, sm * s_rob)), 0.15]
                if has_wings:
                    x0 += [
                        -1.2, 0.0, math.log(max(s_min, 1.2 * s_rob)),
                        -1.5, 0.0, math.log(max(s_min, 1.1 * s_rob)),
                    ]
                inits.append(np.clip(np.array(x0, dtype=np.float64), lo_arr, hi_arr))

        best_res = None
        for x0 in inits:
            res = optimize.minimize(
                fun=lambda th: _eval_obj(th, gamma, has_wings)[0],
                x0=x0,
                method="L-BFGS-B",
                bounds=bnds,
                options={"ftol": 1e-10, "gtol": 1e-7, "maxiter": 180},
            )
            if best_res is None or res.fun < best_res.fun:
                best_res = res
        return best_res

    def _compute_metrics_and_sandwich(p: np.ndarray, gamma: float, has_wings: bool) -> Dict[str, float]:
        obj, L_pure, A, B, intr = _eval_obj(p, gamma, has_wings)
        m0, eta0, s0, lam, pi0_core, piR, muR, sR, piL, muL, sL = _unpack(p, has_wings)
        pi_tot_raw = A / max(B, 1e-300)
        pi_tot = float(np.clip(pi_tot_raw, 0.0, 1.0))
        pi0_raw = pi_tot_raw * pi0_core
        pi0_eff = pi_tot * pi0_core

        p_lo, p_hi = 0.5 * alpha, 1.0 - 0.5 * alpha
        lrl = boxcox_haar_quantile(m0, s0, lam, p_lo)
        url = boxcox_haar_quantile(m0, s0, lam, p_hi)

        f0_raw = np.exp(np.clip(boxcox_haar_log_pdf(u_grid, m0, eta0, lam), -700.0, 50.0))
        f0_conv = _safe_matmul(W_b, f0_raw)
        viol = np.maximum(0.0, pi0_eff * f0_conv - g_upper)
        evi = float(np.trapezoid(viol, u_grid)) / max(pi0_eff, 1e-6)

        if not compute_diagnostics:
            return {
                "gamma": float(gamma), "m_u": m0, "s_u": s0, "eta": eta0, "lam": lam,
                "pi0_raw": float(pi0_raw), "pi0": float(pi0_eff), "pi_tot": pi_tot,
                "pi_right": float(pi_tot * piR), "pi_left": float(pi_tot * piL),
                "core_intrusion": float(intr), "lrl": lrl, "url": url,
                "se_lrl": 0.0, "se_url": 0.0, "evi": evi, "vif_lam": 1.0,
                "obj": float(obj), "L_pure": float(L_pure), "params": p.copy(),
            }

        # Full-parameter Sandwich variance
        d = p.size
        eps_s = 1e-5
        if not has_wings:
            log_f = boxcox_haar_log_pdf(u_uniq, m0, eta0, lam)
            S_u = boxcox_haar_score(u_uniq, m0, eta0, lam)
            _, c = compute_b_gamma_and_c_gamma(m0, eta0, lam, gamma, gh_t, gh_w, need_c=True)
            ratio = np.exp(np.clip(gamma * log_f - math.log(max(A, 1e-300)), -700.0, 50.0))
        else:
            mv_u = np.maximum(_mix_density(u_uniq, p, True), 1e-300)
            mv_g = np.maximum(_mix_density(u_grid, p, True), 1e-300)
            S_u = np.empty((u_uniq.size, d), dtype=np.float64)
            S_g = np.empty((u_grid.size, d), dtype=np.float64)
            for j in range(d):
                pp, pm = p.copy(), p.copy()
                pp[j] += eps_s; pm[j] -= eps_s
                S_u[:, j] = (
                    np.log(np.maximum(_mix_density(u_uniq, pp, True), 1e-300))
                    - np.log(np.maximum(_mix_density(u_uniq, pm, True), 1e-300))
                ) / (2.0 * eps_s)
                S_g[:, j] = (
                    np.log(np.maximum(_mix_density(u_grid, pp, True), 1e-300))
                    - np.log(np.maximum(_mix_density(u_grid, pm, True), 1e-300))
                ) / (2.0 * eps_s)
            mg_pow = mv_g ** (1.0 + gamma)
            denom_c = float(np.trapezoid(mg_pow, u_grid))
            c = np.array(
                [float(np.trapezoid(mg_pow * S_g[:, j], u_grid)) / max(denom_c, 1e-300) for j in range(d)],
                dtype=np.float64,
            )
            ratio = (mv_u ** gamma) / max(A, 1e-300)

        psi_i = -ratio[:, None] * (S_u - c[None, :])
        K = _safe_matmul(psi_i.T * w[None, :], psi_i)

        H = np.zeros((d, d), dtype=np.float64)
        h_steps = np.full(d, 5e-4, dtype=np.float64)
        h_steps[0] = 3e-4 * max(s0, 0.02)
        h_steps[1] = 3e-4
        h_steps[2] = 6e-4
        for i in range(d):
            hi = h_steps[i]
            pp, pm = p.copy(), p.copy()
            pp[i] += hi; pm[i] -= hi
            fp = _eval_obj(pp, gamma, has_wings)[0]
            fm = _eval_obj(pm, gamma, has_wings)[0]
            H[i, i] = (fp - 2.0 * obj + fm) / (hi * hi)
            for j in range(i + 1, d):
                hj = h_steps[j]
                tpp, tpm, tmp, tmm = p.copy(), p.copy(), p.copy(), p.copy()
                tpp[i] += hi; tpp[j] += hj
                tpm[i] += hi; tpm[j] -= hj
                tmp[i] -= hi; tmp[j] += hj
                tmm[i] -= hi; tmm[j] -= hj
                val = (
                    _eval_obj(tpp, gamma, has_wings)[0]
                    - _eval_obj(tpm, gamma, has_wings)[0]
                    - _eval_obj(tmp, gamma, has_wings)[0]
                    + _eval_obj(tmm, gamma, has_wings)[0]
                ) / (4.0 * hi * hj)
                H[i, j] = val
                H[j, i] = val

        eigvals = np.linalg.eigvalsh(H)
        if not np.all(np.isfinite(eigvals)) or eigvals[0] <= 1e-6:
            min_e = float(eigvals[0]) if np.isfinite(eigvals[0]) else 0.0
            H_reg = np.nan_to_num(H, nan=0.0, posinf=0.0, neginf=0.0) + (abs(min_e) + 1e-4) * np.eye(d)
        else:
            H_reg = H
        try:
            H_inv = np.linalg.inv(H_reg)
        except np.linalg.LinAlgError:
            H_inv = np.linalg.pinv(H_reg)

        Sigma_core = (_safe_matmul(_safe_matmul(H_inv, K), H_inv.T) / float(N))[:3, :3]
        vif_lam = float(max(1.0, abs(H_reg[2, 2] * H_inv[2, 2])))

        G = np.zeros((2, 3), dtype=np.float64)
        for j in range(3):
            hj = 1e-5
            tp, tm = p[:3].copy(), p[:3].copy()
            tp[j] += hj; tm[j] -= hj
            G[0, j] = (
                boxcox_haar_quantile(tp[0], math.exp(tp[1]), tp[2], p_lo)
                - boxcox_haar_quantile(tm[0], math.exp(tm[1]), tm[2], p_lo)
            ) / (2.0 * hj)
            G[1, j] = (
                boxcox_haar_quantile(tp[0], math.exp(tp[1]), tp[2], p_hi)
                - boxcox_haar_quantile(tm[0], math.exp(tm[1]), tm[2], p_hi)
            ) / (2.0 * hj)

        if np.all(np.isfinite(G)) and np.all(np.isfinite(Sigma_core)):
            Sigma_psi = _safe_matmul(_safe_matmul(G, Sigma_core), G.T)
            se_lrl = float(math.sqrt(max(0.0, Sigma_psi[0, 0])))
            se_url = float(math.sqrt(max(0.0, Sigma_psi[1, 1])))
        else:
            se_lrl, se_url = float("nan"), float("nan")

        return {
            "gamma": float(gamma),
            "m_u": m0,
            "s_u": s0,
            "eta": eta0,
            "lam": lam,
            "pi0_raw": float(pi0_raw),
            "pi0": float(pi0_eff),
            "pi_tot": pi_tot,
            "pi_right": float(pi_tot * piR),
            "pi_left": float(pi_tot * piL),
            "core_intrusion": float(intr),
            "lrl": lrl,
            "url": url,
            "se_lrl": se_lrl,
            "se_url": se_url,
            "evi": evi,
            "vif_lam": vif_lam,
            "obj": float(obj),
            "L_pure": float(L_pure),
            "params": p.copy(),
        }

    # --- Step 1: Parsimonious Model Selection at pilot gamma = 0.50 ---
    g_pilot = 0.50
    res_c = _fit_at_gamma(g_pilot, has_wings=False)
    res_crl = _fit_at_gamma(g_pilot, has_wings=True)
    _, _, _, _, _, piR_p, _, _, piL_p, _, _ = _unpack(res_crl.x, has_wings=True)

    gain = float(res_c.fun - res_crl.fun)
    # Require meaningful objective improvement relative to the core scale
    min_gain = max(0.0012, 2.5 * math.log(N) / N)
    use_wings = (gain >= min_gain) and ((piR_p + piL_p) >= 0.04)
    model_type = "C+RL" if use_wings else "C"
    pilot_x = res_crl.x.copy() if use_wings else res_c.x.copy()

    # --- Step 2: Outward Homotopy γ-Continuation Path ---
    gammas_sorted = np.sort(gammas)
    hi_gammas = [float(g) for g in gammas_sorted if g >= g_pilot]
    lo_gammas = list(reversed([float(g) for g in gammas_sorted if g < g_pilot]))

    path_hi: List[Dict[str, float]] = []
    x_prev = pilot_x.copy()
    for gk in hi_gammas:
        r = _fit_at_gamma(gk, has_wings=use_wings, x_prev=x_prev)
        rec = _compute_metrics_and_sandwich(r.x, gk, has_wings=use_wings)
        rec["valid"] = bool(
            np.isfinite(rec["lrl"]) and np.isfinite(rec["url"])
            and rec["lrl"] < rec["url"] and rec["s_u"] > 1.05 * s_min
        )
        path_hi.append(rec)
        if rec["valid"]:
            x_prev = r.x.copy()

    path_lo: List[Dict[str, float]] = []
    x_prev = pilot_x.copy()
    for gk in lo_gammas:
        r = _fit_at_gamma(gk, has_wings=use_wings, x_prev=x_prev)
        rec = _compute_metrics_and_sandwich(r.x, gk, has_wings=use_wings)
        rec["valid"] = bool(
            np.isfinite(rec["lrl"]) and np.isfinite(rec["url"])
            and rec["lrl"] < rec["url"] and rec["s_u"] > 1.05 * s_min
        )
        path_lo.append(rec)
        if rec["valid"]:
            x_prev = r.x.copy()

    path = list(reversed(path_lo)) + path_hi
    valid_recs = [r for r in path if r["valid"]] or [path[len(path) // 2]]

    # --- Step 3: Adaptive γ* (Plateau-anchored Warwick-Jones AMSE) ---
    gamma_rob = [r for r in valid_recs if 0.35 <= r["gamma"] <= 1.05] or valid_recs
    anchor_cands = [r for r in valid_recs if 0.50 <= r["gamma"] <= 1.05] or gamma_rob

    best_anchor = anchor_cands[0]
    if len(anchor_cands) >= 2:
        best_slope = float("inf")
        for idx, r in enumerate(anchor_cands):
            sd_ri = max((r["url"] - r["lrl"]) / 3.92, 1e-6)
            slopes = []
            if idx > 0:
                rp = anchor_cands[idx - 1]
                dg = max(r["gamma"] - rp["gamma"], 1e-6)
                slopes.append(max(abs(r["lrl"] - rp["lrl"]), abs(r["url"] - rp["url"])) / (sd_ri * dg))
            if idx < len(anchor_cands) - 1:
                rn = anchor_cands[idx + 1]
                dg = max(rn["gamma"] - r["gamma"], 1e-6)
                slopes.append(max(abs(rn["lrl"] - r["lrl"]), abs(rn["url"] - r["url"])) / (sd_ri * dg))
            ls = float(np.mean(slopes))
            if ls < best_slope:
                best_slope = ls
                best_anchor = r

    amse_cands = [r for r in valid_recs if r["gamma"] <= best_anchor["gamma"] + 1e-9] or [best_anchor]
    sd_anc = max((best_anchor["url"] - best_anchor["lrl"]) / 3.92, 1e-6)
    best_star = best_anchor
    best_amse = float("inf")
    for r in amse_cands:
        bias2 = ((r["lrl"] - best_anchor["lrl"]) / sd_anc) ** 2 + ((r["url"] - best_anchor["url"]) / sd_anc) ** 2
        var = (
            (r["se_lrl"] / sd_anc) ** 2 + (r["se_url"] / sd_anc) ** 2
            if np.isfinite(r["se_lrl"]) and np.isfinite(r["se_url"])
            else 0.0
        )
        amse = bias2 + var
        if amse < best_amse:
            best_amse = amse
            best_star = r

    # --- Step 4: 4D Asymmetric Clinical Reliability Certificate ---
    lrl = float(best_star["lrl"])
    url = float(best_star["url"])
    se_lrl = float(best_star["se_lrl"]) if np.isfinite(best_star["se_lrl"]) else 0.0
    se_url = float(best_star["se_url"]) if np.isfinite(best_star["se_url"]) else 0.0
    sd_ri = max((url - lrl) / 3.92, 1e-6)

    ci_lrl = (lrl - 1.96 * se_lrl, lrl + 1.96 * se_lrl)
    ci_url = (url - 1.96 * se_url, url + 1.96 * se_url)
    pbr_lrl = (1.96 * se_lrl) / sd_ri
    pbr_url = (1.96 * se_url) / sd_ri

    drift_set = list(gamma_rob)
    if all(abs(r["gamma"] - best_star["gamma"]) > 1e-9 for r in drift_set):
        drift_set.append(best_star)
    lrl_vals = np.array([r["lrl"] for r in drift_set], dtype=np.float64)
    url_vals = np.array([r["url"] for r in drift_set], dtype=np.float64)
    dlo_l, dhi_l = float(np.min(lrl_vals)), float(np.max(lrl_vals))
    dlo_u, dhi_u = float(np.min(url_vals)), float(np.max(url_vals))
    dbr_lrl = (dhi_l - dlo_l) / sd_ri
    dbr_url = (dhi_u - dlo_u) / sd_ri
    has_plateau = (len(gamma_rob) >= 3) and (max(dbr_lrl, dbr_url) <= 0.375)

    tui_lrl = (min(ci_lrl[0], dlo_l), max(ci_lrl[1], dhi_l))
    tui_url = (min(ci_url[0], dlo_u), max(ci_url[1], dhi_u))

    p_star = best_star["params"]
    m0_s, eta0_s, s0_s, lam_s, pi0_core_s, piR_s, muR_s, sR_s, piL_s, muL_s, sL_s = _unpack(p_star, use_wings)
    pi_tot_s = float(best_star["pi_tot"])
    pi0_eff_s = float(best_star["pi0"])

    f0_raw = np.exp(np.clip(boxcox_haar_log_pdf(u_grid, m0_s, eta0_s, lam_s), -700.0, 50.0))
    f0_conv = _safe_matmul(W_b, f0_raw)
    sub_raw = pi0_eff_s * f0_raw
    sub_conv = pi0_eff_s * f0_conv
    if use_wings:
        w_raw = pi_tot_s * (piR_s * _norm_pdf(u_grid, muR_s, sR_s) + piL_s * _norm_pdf(u_grid, muL_s, sL_s))
        wing_conv = _safe_matmul(W_b, w_raw)
    else:
        wing_conv = np.zeros_like(u_grid)

    m_tot_conv = sub_conv + wing_conv
    post_h = np.clip(sub_conv / np.maximum(np.maximum(g_kde, m_tot_conv), 1e-12), 0.0, 1.0)

    def _region_purity(q_lo: float, q_hi: float) -> float:
        x_lo = boxcox_haar_quantile(m0_s, s0_s, lam_s, q_lo)
        x_hi = boxcox_haar_quantile(m0_s, s0_s, lam_s, q_hi)
        if not (np.isfinite(x_lo) and np.isfinite(x_hi) and x_lo > 0 and x_hi > x_lo):
            return 0.0
        u_lo, u_hi = math.log(x_lo), math.log(x_hi)
        mask = (u_grid >= u_lo) & (u_grid <= u_hi)
        if np.sum(mask) < 2:
            return float(np.interp(0.5 * (u_lo + u_hi), u_grid, post_h))
        denom_grid = np.maximum(g_kde[mask], m_tot_conv[mask])
        num = float(np.trapezoid(np.minimum(sub_conv[mask], denom_grid), u_grid[mask]))
        den = float(np.trapezoid(denom_grid, u_grid[mask]))
        return float(np.clip(num / max(den, 1e-12), 0.0, 1.0))

    core_purity = _region_purity(0.25, 0.75)
    bci_lrl = 1.0 - _region_purity(0.01, 0.10)
    bci_url = 1.0 - _region_purity(0.90, 0.99)

    evi_s = float(best_star["evi"])
    vif_lam_s = float(best_star["vif_lam"])
    intr_s = float(best_star["core_intrusion"])

    grade_lrl, reasons_lrl = _grade_single_limit(
        dbr_lrl, pbr_lrl, bci_lrl, core_purity, evi_s, vif_lam_s, intr_s, pi0_eff_s, len(valid_recs), has_plateau
    )
    grade_url, reasons_url = _grade_single_limit(
        dbr_url, pbr_url, bci_url, core_purity, evi_s, vif_lam_s, intr_s, pi0_eff_s, len(valid_recs), has_plateau
    )

    clean_path = [{k: v for k, v in r.items() if k != "params"} for r in path]
    return HELResult(
        lrl=lrl, url=url, se_lrl=se_lrl, se_url=se_url,
        ci_lrl=ci_lrl, ci_url=ci_url, tui_lrl=tui_lrl, tui_url=tui_url,
        model_type=model_type, gamma_star=float(best_star["gamma"]),
        gamma_anchor=float(best_anchor["gamma"]),
        m_u=float(m0_s), s_u=float(s0_s), lam=float(lam_s),
        pi0=float(pi0_eff_s), pi0_raw=float(best_star["pi0_raw"]),
        pi_tot=pi_tot_s, pi_right=float(best_star["pi_right"]),
        pi_left=float(best_star["pi_left"]), core_intrusion=intr_s,
        pbr_lrl=float(pbr_lrl), pbr_url=float(pbr_url),
        dbr_lrl=float(dbr_lrl), dbr_url=float(dbr_url),
        bci_lrl=float(bci_lrl), bci_url=float(bci_url),
        core_purity=float(core_purity), evi=evi_s, vif_lam=vif_lam_s,
        has_plateau=bool(has_plateau),
        grade_lrl=grade_lrl, grade_url=grade_url,
        reasons_lrl=reasons_lrl, reasons_url=reasons_url,
        n_obs=int(N), n_support=int(u_uniq.size), bandwidth_u=float(b),
        runtime_sec=float(time.perf_counter() - t0),
        path=clean_path, u_grid=u_grid, g_kde=g_kde, g_se=g_se,
        sub_density_conv=sub_conv, sub_density_raw=sub_raw,
        wing_density_conv=wing_conv, post_healthy=post_h,
    )


def _run_self_tests() -> None:
    print("=== HEL Mathematical & Synthetic Robustness Self-Tests ===")
    gh_x, gh_wt = hermgauss(41)
    gh_t, gh_w = math.sqrt(2.0) * gh_x, gh_wt / math.sqrt(math.pi)
    m_u, s_u, gamma = math.log(6.0), 0.22, 0.50
    eta = math.log(s_u)
    for lam in (-0.3, 0.0, 0.3, 1.0):
        u_dense = np.linspace(m_u - 20 * s_u, m_u + 12 * s_u, 40001)
        f_dense = np.exp(boxcox_haar_log_pdf(u_dense, m_u, eta, lam))
        area = float(np.trapezoid(f_dense, u_dense))
        b_dense = float(np.trapezoid(f_dense ** (1.0 + gamma), u_dense))
        b_gh, _ = compute_b_gamma_and_c_gamma(m_u, eta, lam, gamma, gh_t, gh_w)
        assert abs(area - 1.0) < 1e-6 and abs(b_gh - b_dense) / b_dense < 1e-5
    print("  [PASS] Quadrature & normalization tests (err < 1e-6).")

    # Portable synthetic test: Box-Cox healthy core (true RI ~3.50-9.50) + 30% S4 asymmetric contamination
    rng = np.random.default_rng(2026)
    n_h, n_c_lo, n_c_hi = 7000, 750, 2250
    lam_true = 0.15
    # Calibrated parameters giving LRL=3.50, URL=9.50
    u_lo_t, u_hi_t = math.log(3.50), math.log(9.50)
    z_span = 1.959964
    def _solve_ms():
        m0 = 0.5 * (u_lo_t + u_hi_t)
        s0 = 0.25
        for _ in range(40):
            f_lo = math.expm1(lam_true * (u_lo_t - m0)) / lam_true
            f_hi = math.expm1(lam_true * (u_hi_t - m0)) / lam_true
            s0 = (f_hi - f_lo) / (2.0 * z_span)
            m0 += 0.5 * ((f_hi + f_lo) / (2.0 * z_span * s0 + 1e-9)) * s0
        return m0, s0
    m_t, s_t = _solve_ms()
    true_lrl = boxcox_haar_quantile(m_t, s_t, lam_true, 0.025)
    true_url = boxcox_haar_quantile(m_t, s_t, lam_true, 0.975)
    sd_ri = (true_url - true_lrl) / 3.92

    z_h = rng.normal(0.0, 1.0, n_h)
    base_h = 1.0 + lam_true * s_t * z_h
    base_h = base_h[base_h > 0.01][:n_h]
    x_h = np.exp(m_t + np.log(base_h) / lam_true)
    x_lo = np.exp(rng.normal(math.log(2.6), 0.28, n_c_lo))
    x_hi = np.exp(rng.normal(math.log(11.8), 0.34, n_c_hi))
    x_mix = np.clip(np.concatenate([x_h, x_lo, x_hi]), 0.20, 150.0)

    res = fit_hel(x_mix, compute_diagnostics=True)
    br_l = (res.lrl - true_lrl) / sd_ri
    br_u = (res.url - true_url) / sd_ri
    max_br = max(abs(br_l), abs(br_u))
    assert max_br < 0.375, f"Synthetic S4 30% test exceeded BR limit: {max_br:.3f}"
    summary = res.summary_dict()
    assert "lrl" in summary and "grade_lrl" in summary
    print(
        f"  [PASS] Synthetic S4 (30% contam., N={res.n_obs}) [{res.model_type}]: "
        f"True [{true_lrl:.2f}, {true_url:.2f}] vs HEL [{res.lrl:.2f}, {res.url:.2f}] "
        f"BR=[{br_l:+.3f}, {br_u:+.3f}] pi0={res.pi0:.2f} G={res.grade_lrl}/{res.grade_url} "
        f"({res.runtime_sec:.2f} s)"
    )
    print("=== HEL SELF-TESTS COMPLETE ===")


if __name__ == "__main__":
    _run_self_tests()
