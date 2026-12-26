#!/usr/bin/env python3
"""
HEL Indirect Reference Interval Analysis CLI (`HEL间接法构建参考区间`)

Supports single `.xlsx`/`.csv` files or directories of lab exports, with:
  - Bilingual column auto-detection (Chinese / English)
  - Optional patient-level earliest-record deduplication
  - Optional age parsing & range filtering
  - Optional Cohen's d sex partitioning check (auto / always / never)
  - Optional 7-cohort clinical department stratification (`--stratify-dept`)
  - Zero-bootstrap HEL estimation with analytical 95% CIs, TUI, and Grade A/B/C gating
  - Optional direct-RIs Bias Ratio (BR_LRL, BR_URL) & abnormal proportion evaluation
  - Color-coded Excel summary workbook, CSV, JSON, and 4-panel PNG/vector-PDF diagnostics

Author: Haihong He (Shenzhen Hospital, Southern Medical University, herotod83@smu.edu.cn)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from hel_core import HELResult, boxcox_haar_log_pdf, fit_hel

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#222222",
    "axes.linewidth": 1.0,
})

# Bilingual column alias maps
COL_ALIASES: Dict[str, List[str]] = {
    "value": ["结果", "检验结果", "测定值", "result", "value", "val", "conc", "measurement"],
    "sex": ["性别", "gender", "sex"],
    "age": ["年龄", "age"],
    "date": ["测定时间", "检验时间", "日期", "时间", "date", "datetime", "timestamp", "test_date"],
    "id": ["病人ID", "患者ID", "patient_id", "pid", "id", "病历号", "住院号", "门诊号", "mrn"],
    "dept": ["送检科室", "科室", "开单科室", "department", "dept", "ward", "clinic"],
}

GRADE_FILLS = {
    "A": PatternFill(start_color="D1FAE5", end_color="D1FAE5", fill_type="solid"),
    "B": PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid"),
    "C": PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid"),
}
GRADE_COLORS = {"A": "#065F46", "B": "#92400E", "C": "#991B1B"}


def _detect_col(df: pd.DataFrame, field: str, explicit: Optional[str]) -> Optional[str]:
    if explicit:
        if explicit not in df.columns:
            raise KeyError(f"Column '{explicit}' for '{field}' not found. Available: {list(df.columns)}")
        return explicit
    col_map = {str(c).strip().lower(): c for c in df.columns}
    for alias in COL_ALIASES[field]:
        key = alias.lower()
        if key in col_map:
            return col_map[key]
    for col in df.columns:
        low = str(col).strip().lower()
        if any(a.lower() in low for a in COL_ALIASES[field]):
            return col
    return None


def _parse_age_series(series: pd.Series) -> pd.Series:
    """Parse numeric or Chinese/English age strings (e.g. '52岁', '36Y', '6月')."""
    out = np.full(len(series), np.nan, dtype=np.float64)
    for i, raw in enumerate(series.values):
        if raw is None or (isinstance(raw, float) and math.isnan(raw)):
            continue
        if isinstance(raw, (int, float, np.number)):
            out[i] = float(raw)
            continue
        s = str(raw).strip()
        if not s:
            continue
        m_num = re.search(r"(\d+(?:\.\d+)?)", s)
        if not m_num:
            continue
        val = float(m_num.group(1))
        if "月" in s or s.lower().endswith("m"):
            val /= 12.0
        elif "天" in s or "日" in s or s.lower().endswith("d"):
            val /= 365.25
        elif "周" in s or s.lower().endswith("w"):
            val /= 52.1775
        out[i] = val
    return pd.Series(out, index=series.index)


def _normalize_sex(series: pd.Series) -> pd.Series:
    def _map(v) -> Optional[str]:
        if pd.isna(v):
            return None
        s = str(v).strip().lower()
        if s in ("男", "m", "male", "1"):
            return "Male"
        if s in ("女", "f", "female", "2"):
            return "Female"
        if "男" in s or s.startswith("male"):
            return "Male"
        if "女" in s or s.startswith("female"):
            return "Female"
        return None
    return series.map(_map)


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = a.size, b.size
    if na < 2 or nb < 2:
        return 0.0
    va = float(np.var(a, ddof=1))
    vb = float(np.var(b, ddof=1))
    pooled = math.sqrt(max(((na - 1) * va + (nb - 1) * vb) / max(na + nb - 2, 1), 1e-18))
    return float((np.mean(a) - np.mean(b)) / pooled)


def _sanitize_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_#-]+", "_", name).strip("_") or "analyte"


def _load_file(path: Path) -> pd.DataFrame:
    suf = path.suffix.lower()
    if suf in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if suf == ".csv":
        for enc in ("utf-8-sig", "utf-8", "gb18030"):
            try:
                return pd.read_csv(path, encoding=enc)
            except UnicodeDecodeError:
                continue
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file format: {path}")


def _build_cohorts(
    df: pd.DataFrame,
    id_col: Optional[str],
    date_col: Optional[str],
    dept_col: Optional[str],
    dedup_mode: str,
    stratify_dept: bool,
) -> List[Tuple[str, pd.DataFrame]]:
    if stratify_dept and dept_col is not None:
        dept = df[dept_col].fillna("").astype(str).str.strip()
        is_hc = dept.str.contains("健康管理中心|体检|health", case=False, regex=True)
        is_icued = (
            dept.str.contains("ICU|急诊|重症|抢救|监护|发热|emergency|critical", case=False, regex=True)
            & ~dept.str.contains("呼吸与危重症医学科门诊", case=False)
        )
        is_ob = dept.str.contains("产科|obstet", case=False, regex=True) & ~is_hc & ~is_icued
        is_out = dept.str.contains("门诊|outpatient|clinic", case=False, regex=True) & ~is_hc & ~is_ob & ~is_icued
        is_inp = ~is_hc & ~is_ob & ~is_icued & ~is_out & (dept != "")

        if id_col is not None:
            if date_col is not None:
                df_dedup = df.sort_values([date_col], na_position="last").drop_duplicates(subset=[id_col], keep="first")
            else:
                df_dedup = df.drop_duplicates(subset=[id_col], keep="first")
        else:
            df_dedup = df.copy()

        return [
            ("All_Raw", df),
            ("All_Dedup", df_dedup),
            ("HealthCheck", df.loc[is_hc]),
            ("Outpatient", df.loc[is_out]),
            ("Inpatient", df.loc[is_inp]),
            ("ICU_ED", df.loc[is_icued]),
            ("Obstetrics", df.loc[is_ob]),
        ]

    if dedup_mode == "earliest" and id_col is not None:
        if date_col is not None:
            df_dedup = df.sort_values([date_col], na_position="last").drop_duplicates(subset=[id_col], keep="first")
        else:
            df_dedup = df.drop_duplicates(subset=[id_col], keep="first")
        return [("Dedup_Earliest", df_dedup)]

    return [("All", df)]


def _plot_diagnostic(
    res: HELResult,
    values: np.ndarray,
    analyte: str,
    cohort: str,
    out_png: Path,
    ref_lrl: Optional[float] = None,
    ref_url: Optional[float] = None,
    save_pdf: bool = False,
) -> None:
    fig = plt.figure(figsize=(13.0, 9.2), dpi=220)
    gs = GridSpec(2, 2, figure=fig, wspace=0.28, hspace=0.34, left=0.07, right=0.97, top=0.90, bottom=0.08)

    fig.suptitle(
        f"HEL Indirect RIs Diagnostics — {analyte} | {cohort} (N={res.n_obs:,}, Model={res.model_type})",
        fontsize=14,
        fontweight="bold",
        y=0.96,
    )

    # Panel A: Log-space distribution + fitted healthy core + wings
    ax_a = fig.add_subplot(gs[0, 0])
    u = np.log(values)
    u_grid = res.u_grid
    lo_u, hi_u = float(u_grid[0]), float(u_grid[-1])
    u_clip = u[(u >= lo_u) & (u <= hi_u)]
    ax_a.hist(u_clip, bins=70, density=True, color="#CBD5E1", edgecolor="none", alpha=0.85, label="Observed data")
    ax_a.plot(u_grid, res.g_kde, color="#1E293B", lw=1.6, label="Empirical KDE")
    ax_a.fill_between(u_grid, 0, res.sub_density_conv, color="#10B981", alpha=0.28, label=f"Healthy core (π₀={res.pi0:.2f})")
    ax_a.plot(u_grid, res.sub_density_conv, color="#047857", lw=2.0)
    if res.wing_density_conv is not None and float(np.max(res.wing_density_conv)) > 1e-4:
        ax_a.plot(u_grid, res.wing_density_conv, color="#DC2626", lw=1.8, ls="--", label="Wing absorbers")
    ax_a.axvline(math.log(res.lrl), color="#047857", lw=1.8, ls="-", label=f"HEL RIs: {res.lrl:.2f}–{res.url:.2f}")
    ax_a.axvline(math.log(res.url), color="#047857", lw=1.8, ls="-")
    if ref_lrl is not None and ref_url is not None and ref_lrl > 0 and ref_url > ref_lrl:
        ax_a.axvline(math.log(ref_lrl), color="#1D4ED8", lw=1.4, ls=":", label=f"Direct RIs: {ref_lrl:g}–{ref_url:g}")
        ax_a.axvline(math.log(ref_url), color="#1D4ED8", lw=1.4, ls=":")
    ax_a.set_title("A", loc="left", fontweight="bold", fontsize=13)
    ax_a.set_xlabel("Haar Log-Space U = ln(X)", fontsize=10.5, fontweight="bold")
    ax_a.set_ylabel("Density", fontsize=10.5, fontweight="bold")
    ax_a.legend(fontsize=8.2, frameon=True, loc="upper right", framealpha=0.92)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # Panel B: Homotopy gamma-continuation path
    ax_b = fig.add_subplot(gs[0, 1])
    path_valid = [r for r in res.path if r.get("valid", True)]
    if path_valid:
        gs_arr = np.array([r["gamma"] for r in path_valid])
        l_arr = np.array([r["lrl"] for r in path_valid])
        u_arr = np.array([r["url"] for r in path_valid])
        l_se = np.array([r["se_lrl"] for r in path_valid])
        u_se = np.array([r["se_url"] for r in path_valid])
        ax_b.axvspan(0.35, 1.05, color="#ECFDF5", alpha=0.85, label="Plateau Γ_rob")
        ax_b.errorbar(gs_arr, l_arr, yerr=1.96 * l_se, fmt="o-", color="#0284C7", lw=1.7, capsize=3, label="LRL ± 95% CI")
        ax_b.errorbar(gs_arr, u_arr, yerr=1.96 * u_se, fmt="s-", color="#DC2626", lw=1.7, capsize=3, label="URL ± 95% CI")
        ax_b.axvline(res.gamma_star, color="#111827", lw=1.6, ls="--", label=f"γ* = {res.gamma_star:.2f}")
    ax_b.set_title("B", loc="left", fontweight="bold", fontsize=13)
    ax_b.set_xlabel("Robustness Parameter γ", fontsize=10.5, fontweight="bold")
    ax_b.set_ylabel("Estimated Reference Limit", fontsize=10.5, fontweight="bold")
    ax_b.legend(fontsize=8.2, frameon=True, loc="best", framealpha=0.92)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # Panel C: Posterior healthy probability P(Healthy | X = x)
    ax_c = fig.add_subplot(gs[1, 0])
    x_grid = np.exp(u_grid)
    x_lo_view = max(float(np.exp(u_grid[0])), res.lrl * 0.45)
    x_hi_view = min(float(np.exp(u_grid[-1])), res.url * 1.85)
    mask = (x_grid >= x_lo_view) & (x_grid <= x_hi_view)
    ax_c.plot(x_grid[mask], res.post_healthy[mask], color="#0F766E", lw=2.2, label="P(Healthy | X = x)")
    ax_c.axhline(0.75, color="#D97706", lw=1.2, ls="--", label="Review threshold (75%)")
    ax_c.axvline(res.lrl, color="#047857", lw=1.6, ls="-")
    ax_c.axvline(res.url, color="#047857", lw=1.6, ls="-")
    if ref_lrl is not None and ref_url is not None:
        ax_c.axvline(ref_lrl, color="#1D4ED8", lw=1.2, ls=":")
        ax_c.axvline(ref_url, color="#1D4ED8", lw=1.2, ls=":")
    ax_c.set_ylim(-0.03, 1.05)
    ax_c.set_title("C", loc="left", fontweight="bold", fontsize=13)
    ax_c.set_xlabel("Analyte Concentration", fontsize=10.5, fontweight="bold")
    ax_c.set_ylabel("Posterior Healthy Probability", fontsize=10.5, fontweight="bold")
    ax_c.legend(fontsize=8.2, frameon=True, loc="lower left", framealpha=0.92)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # Panel D: Explainable Grade A/B/C 4D Reliability Scorecard
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.axis("off")
    ax_d.set_title("D", loc="left", fontweight="bold", fontsize=13)

    gl_col = GRADE_COLORS[res.grade_lrl]
    gu_col = GRADE_COLORS[res.grade_url]
    ax_d.text(0.02, 0.94, f"LRL Grade: {res.grade_lrl}", fontsize=13, fontweight="bold", color=gl_col,
              bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=gl_col, lw=2))
    ax_d.text(0.52, 0.94, f"URL Grade: {res.grade_url}", fontsize=13, fontweight="bold", color=gu_col,
              bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=gu_col, lw=2))

    lines = [
        f"Estimated 95% RIs:  [{res.lrl:.3f}, {res.url:.3f}]  (λ = {res.lam:.3f})",
        f"LRL 95% CI / TUI :  [{res.ci_lrl[0]:.3f}, {res.ci_lrl[1]:.3f}] / [{res.tui_lrl[0]:.3f}, {res.tui_lrl[1]:.3f}]",
        f"URL 95% CI / TUI :  [{res.ci_url[0]:.3f}, {res.ci_url[1]:.3f}] / [{res.tui_url[0]:.3f}, {res.tui_url[1]:.3f}]",
        f"Healthy Fraction :  π₀ = {res.pi0*100:.1f}%   |   Core Purity = {res.core_purity*100:.1f}%",
        f"Envelope Violation: EVI = {res.evi*100:.2f}%  |   Wing Intrusion = {res.core_intrusion*100:.1f}%",
        f"Drift Ratio (DBR):  LRL = {res.dbr_lrl:.3f}   |   URL = {res.dbr_url:.3f}  (limit 0.375)",
        f"Prec. Ratio (PBR):  LRL = {res.pbr_lrl:.3f}   |   URL = {res.pbr_url:.3f}  (limit 0.375)",
        f"Boundary (BCI)   :  LRL = {res.bci_lrl*100:.1f}%  |   URL = {res.bci_url*100:.1f}%  (review 25%)",
        f"Skewness VIF_λ   :  {res.vif_lam:.2f}   |   Plateau: {'Yes' if res.has_plateau else 'No'}   |   Time: {res.runtime_sec:.2f} s",
    ]
    y = 0.80
    for ln in lines:
        ax_d.text(0.02, y, ln, fontsize=9.1, family="monospace", color="#111827", va="top")
        y -= 0.068

    r_l = "; ".join(res.reasons_lrl)[:110]
    r_u = "; ".join(res.reasons_url)[:110]
    ax_d.text(0.02, 0.16, f"LRL Note: {r_l}", fontsize=8.3, color=gl_col, va="top", wrap=True)
    ax_d.text(0.02, 0.07, f"URL Note: {r_u}", fontsize=8.3, color=gu_col, va="top", wrap=True)

    fig.savefig(out_png, dpi=220)
    if save_pdf:
        fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)


def _write_excel(
    out_xlsx: Path,
    summary_df: pd.DataFrame,
    sex_df: pd.DataFrame,
    path_df: pd.DataFrame,
) -> None:
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="HEL_RIs_Summary", index=False)
        if not sex_df.empty:
            sex_df.to_excel(writer, sheet_name="Sex_Partition_Check", index=False)
        if not path_df.empty:
            path_df.to_excel(writer, sheet_name="Homotopy_Paths", index=False)

        hdr_fill = PatternFill(start_color="0B3D2E", end_color="0B3D2E", fill_type="solid")
        hdr_font = Font(color="FFFFFF", bold=True, size=10)

        for sname in writer.sheets:
            ws = writer.sheets[sname]
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.fill = hdr_fill
                cell.font = hdr_font
                cell.alignment = Alignment(horizontal="center", vertical="center")
            for ci, col_cells in enumerate(ws.columns, start=1):
                col_name = str(col_cells[0].value or "")
                max_len = max(len(str(c.value or "")) for c in col_cells)
                ws.column_dimensions[get_column_letter(ci)].width = min(max(max_len + 3, 11), 46)
                if sname == "HEL_RIs_Summary" and col_name in ("grade_lrl", "grade_url"):
                    for c in col_cells[1:]:
                        g = str(c.value or "").strip()
                        if g in GRADE_FILLS:
                            c.fill = GRADE_FILLS[g]
                            c.font = Font(bold=True, color=GRADE_COLORS[g].lstrip("#"))
                            c.alignment = Alignment(horizontal="center")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="HEL Indirect Reference Interval Analysis CLI (`HEL间接法构建参考区间`)"
    )
    parser.add_argument("--input", required=True, help="Single .xlsx/.csv file or directory of files.")
    parser.add_argument("--output", default="./hel_results", help="Output directory.")
    parser.add_argument("--value-col", default=None, help="Override result column name.")
    parser.add_argument("--sex-col", default=None, help="Override sex/gender column name.")
    parser.add_argument("--age-col", default=None, help="Override age column name.")
    parser.add_argument("--date-col", default=None, help="Override timestamp column name.")
    parser.add_argument("--id-col", default=None, help="Override patient ID column name.")
    parser.add_argument("--dept-col", default=None, help="Override department column name.")
    parser.add_argument("--age-min", type=float, default=None, help="Minimum age filter (inclusive).")
    parser.add_argument("--age-max", type=float, default=None, help="Maximum age filter (inclusive).")
    parser.add_argument("--dedup", choices=["none", "earliest"], default="none", help="Patient deduplication mode.")
    parser.add_argument("--partition-sex", choices=["auto", "always", "never"], default="auto")
    parser.add_argument("--cohen-d-threshold", type=float, default=0.20, help="Cohen's d threshold for auto sex split.")
    parser.add_argument("--stratify-dept", action="store_true", help="Stratify into 7 hospital clinical sub-cohorts.")
    parser.add_argument("--alpha", type=float, default=0.05, help="Two-sided alpha (0.05 -> 2.5th-97.5th RIs).")
    parser.add_argument("--ref-lrl", type=float, default=None, help="Optional direct-method lower reference limit.")
    parser.add_argument("--ref-url", type=float, default=None, help="Optional direct-method upper reference limit.")
    parser.add_argument("--save-pdf", action="store_true", help="Also save editable TrueType vector PDF plots.")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating diagnostic figures.")
    args = parser.parse_args()

    in_path = Path(args.input).expanduser().resolve()
    out_dir = Path(args.output).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if in_path.is_file():
        files = [in_path]
    elif in_path.is_dir():
        files = sorted(p for p in in_path.iterdir() if p.suffix.lower() in (".xlsx", ".xls", ".csv") and not p.name.startswith("~$"))
    else:
        raise FileNotFoundError(f"Input path does not exist: {in_path}")
    if not files:
        raise ValueError(f"No .xlsx/.xls/.csv files found in {in_path}")

    summary_rows: List[Dict[str, object]] = []
    sex_rows: List[Dict[str, object]] = []
    path_rows: List[Dict[str, object]] = []
    json_records: List[Dict[str, object]] = []

    has_ref = (args.ref_lrl is not None and args.ref_url is not None and args.ref_url > args.ref_lrl)
    sd_ri_ref = (args.ref_url - args.ref_lrl) / 3.92 if has_ref else None

    for fpath in files:
        analyte = fpath.stem
        print(f"\n=== Analyzing {analyte} ({fpath.name}) ===")
        df = _load_file(fpath)

        val_col = _detect_col(df, "value", args.value_col)
        if val_col is None:
            raise KeyError(f"Could not auto-detect result column in {fpath.name}. Columns: {list(df.columns)}")
        sex_col = _detect_col(df, "sex", args.sex_col)
        age_col = _detect_col(df, "age", args.age_col)
        date_col = _detect_col(df, "date", args.date_col)
        id_col = _detect_col(df, "id", args.id_col)
        dept_col = _detect_col(df, "dept", args.dept_col)

        df = df.copy()
        df["_val"] = pd.to_numeric(df[val_col], errors="coerce")
        df = df[df["_val"].notna() & np.isfinite(df["_val"]) & (df["_val"] > 0)].copy()

        if age_col is not None and (args.age_min is not None or args.age_max is not None):
            df["_age"] = _parse_age_series(df[age_col])
            if args.age_min is not None:
                df = df[df["_age"] >= args.age_min]
            if args.age_max is not None:
                df = df[df["_age"] <= args.age_max]
            df = df.copy()

        if date_col is not None:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

        if sex_col is not None:
            df["_sex"] = _normalize_sex(df[sex_col])

        # Optional sex partitioning check on the filtered cohort
        need_sex_split = False
        if sex_col is not None and args.partition_sex != "never":
            m_vals = df.loc[df["_sex"] == "Male", "_val"].to_numpy(dtype=np.float64)
            f_vals = df.loc[df["_sex"] == "Female", "_val"].to_numpy(dtype=np.float64)
            if m_vals.size >= 30 and f_vals.size >= 30:
                d_val = _cohens_d(m_vals, f_vals)
                split_flag = (abs(d_val) >= args.cohen_d_threshold) if args.partition_sex == "auto" else True
                need_sex_split = split_flag
                sex_rows.append({
                    "analyte": analyte,
                    "n_male": int(m_vals.size),
                    "n_female": int(f_vals.size),
                    "median_male": round(float(np.median(m_vals)), 4),
                    "median_female": round(float(np.median(f_vals)), 4),
                    "cohens_d": round(d_val, 4),
                    "threshold": args.cohen_d_threshold,
                    "partitioned": split_flag,
                })
                print(
                    f"  Sex check: Male n={m_vals.size:,} (med {np.median(m_vals):.2f}), "
                    f"Female n={f_vals.size:,} (med {np.median(f_vals):.2f}), "
                    f"Cohen's d={d_val:+.3f} -> {'PARTITION' if split_flag else 'POOLED'}"
                )

        cohorts = _build_cohorts(df, id_col, date_col, dept_col, args.dedup, args.stratify_dept)
        expanded: List[Tuple[str, pd.DataFrame]] = []
        for cname, cdf in cohorts:
            if need_sex_split and "_sex" in cdf.columns and not args.stratify_dept:
                for sx in ("Male", "Female"):
                    sub = cdf[cdf["_sex"] == sx]
                    if len(sub) >= 50:
                        expanded.append((f"{cname}_{sx}", sub))
            else:
                expanded.append((cname, cdf))

        for cname, cdf in expanded:
            arr = cdf["_val"].to_numpy(dtype=np.float64)
            if arr.size < 50:
                print(f"  Skipping {cname}: only {arr.size} valid observations (<50).")
                continue
            res = fit_hel(arr, alpha=args.alpha, compute_diagnostics=True)
            row = {
                "analyte": analyte,
                "cohort": cname,
                "n_obs": res.n_obs,
                "model_type": res.model_type,
                "lrl": round(res.lrl, 4),
                "url": round(res.url, 4),
                "ci_lrl_low": round(res.ci_lrl[0], 4),
                "ci_lrl_high": round(res.ci_lrl[1], 4),
                "ci_url_low": round(res.ci_url[0], 4),
                "ci_url_high": round(res.ci_url[1], 4),
                "tui_lrl_low": round(res.tui_lrl[0], 4),
                "tui_lrl_high": round(res.tui_lrl[1], 4),
                "tui_url_low": round(res.tui_url[0], 4),
                "tui_url_high": round(res.tui_url[1], 4),
                "grade_lrl": res.grade_lrl,
                "grade_url": res.grade_url,
                "gamma_star": round(res.gamma_star, 3),
                "pi0": round(res.pi0, 4),
                "core_purity": round(res.core_purity, 4),
                "evi": round(res.evi, 4),
                "bci_lrl": round(res.bci_lrl, 4),
                "bci_url": round(res.bci_url, 4),
                "pbr_lrl": round(res.pbr_lrl, 4),
                "pbr_url": round(res.pbr_url, 4),
                "dbr_lrl": round(res.dbr_lrl, 4),
                "dbr_url": round(res.dbr_url, 4),
                "vif_lam": round(res.vif_lam, 2),
                "runtime_sec": round(res.runtime_sec, 3),
                "reasons_lrl": "; ".join(res.reasons_lrl),
                "reasons_url": "; ".join(res.reasons_url),
            }
            if has_ref and sd_ri_ref is not None:
                br_l = (res.lrl - args.ref_lrl) / sd_ri_ref
                br_u = (res.url - args.ref_url) / sd_ri_ref
                abn_lo = float(np.mean(arr < args.ref_lrl) * 100.0)
                abn_hi = float(np.mean(arr > args.ref_url) * 100.0)
                row.update({
                    "ref_lrl": args.ref_lrl,
                    "ref_url": args.ref_url,
                    "br_lrl": round(br_l, 4),
                    "br_url": round(br_u, 4),
                    "max_abs_br": round(max(abs(br_l), abs(br_u)), 4),
                    "pass_0375_lrl": abs(br_l) < 0.375,
                    "pass_0375_url": abs(br_u) < 0.375,
                    "abn_low_pct": round(abn_lo, 2),
                    "abn_high_pct": round(abn_hi, 2),
                    "abn_total_pct": round(abn_lo + abn_hi, 2),
                })

            summary_rows.append(row)
            jrec = res.summary_dict()
            jrec.update({"analyte": analyte, "cohort": cname})
            json_records.append(jrec)
            for p_rec in res.path:
                pr = dict(p_rec)
                pr["analyte"] = analyte
                pr["cohort"] = cname
                path_rows.append(pr)

            extra = ""
            if has_ref and sd_ri_ref is not None:
                extra = f" | BR=[{row['br_lrl']:+.2f}, {row['br_url']:+.2f}] Abn={row['abn_total_pct']:.1f}%"
            print(
                f"  {cname:12s} (n={res.n_obs:6d}) [{res.model_type:4s}]: "
                f"{res.lrl:.2f}–{res.url:.2f} | π₀={res.pi0:.2f} | G={res.grade_lrl}/{res.grade_url} "
                f"| γ*={res.gamma_star:.2f} | {res.runtime_sec:.2f}s{extra}"
            )

            if not args.no_plots:
                png_name = f"HEL_Diagnostic_{_sanitize_name(analyte)}_{_sanitize_name(cname)}.png"
                _plot_diagnostic(
                    res, arr, analyte, cname, out_dir / png_name,
                    ref_lrl=args.ref_lrl if has_ref else None,
                    ref_url=args.ref_url if has_ref else None,
                    save_pdf=args.save_pdf,
                )

    summary_df = pd.DataFrame(summary_rows)
    sex_df = pd.DataFrame(sex_rows)
    path_df = pd.DataFrame(path_rows)

    out_xlsx = out_dir / "HEL_Reference_Intervals_Summary.xlsx"
    out_csv = out_dir / "HEL_Reference_Intervals_Summary.csv"
    out_json = out_dir / "HEL_Results.json"
    _write_excel(out_xlsx, summary_df, sex_df, path_df)
    summary_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    with open(out_json, "w", encoding="utf-8") as fp:
        json.dump(json_records, fp, indent=2, ensure_ascii=False)

    print(f"\nSaved Excel : {out_xlsx}")
    print(f"Saved CSV   : {out_csv}")
    print(f"Saved JSON  : {out_json}")
    print(f"Output dir  : {out_dir}")


if __name__ == "__main__":
    main()
