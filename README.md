# HEL Indirect Reference Interval Skill (`HEL间接法构建参考区间`)

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

**HEL** (**H**aar-space **E**nvelope-checked **γ**-**L**ikelihood) is a fast, low-complexity, **zero-bootstrap** indirect reference intervals (RIs) algorithm designed to robustly recover underlying healthy distributions under **unknown pathological contamination** while providing **limit-specific, explainable clinical reliability certificates (Grades A, B, and C)**.

This repository packages HEL as a reusable **Agent Skill** (`HEL间接法构建参考区间`) compatible with Antigravity, Trae, WorkBuddy, and Claude Code, and also serves as a clean standalone Python CLI toolkit.

---

## Key Features

- **Scale-invariant Haar log-space Box–Cox core** (`U = ln(X)`) with exact support compression for rapid estimation even on `N = 100 000+` datasets.
- **Conditional bilateral wing deconvolution (`C` vs `C+RL`)** to absorb adjacent asymmetric pathology without hard truncation windows.
- **Sub-density γ-divergence with closed-form contamination profiling** (`π̂_tot = min(1, Â_γ / B_γ)`), eliminating scale-inflation bias under unknown contamination.
- **Zero-bootstrap analytical uncertainty** via full-parameter sandwich covariance + delta-method 95% CIs and total uncertainty intervals (`TUI`).
- **Asymmetric 4-dimensional clinical reliability gate** independently grading `LRL` and `URL` as **Grade A (Direct Adoption)**, **Grade B (Targeted Review)**, or **Grade C (Active Rejection)**.
- **Turnkey CLI** supporting `.xlsx`/`.csv` files or directories, bilingual LIS column auto-detection, optional Cohen's *d* sex partitioning, 7-sub-cohort hospital stratification, direct-RIs Bias Ratio (`BR`) comparison, Excel/CSV/JSON export, and 4-panel PNG/vector-PDF diagnostics.

## Installation

```bash
git clone https://github.com/herotod/hel-indirect-reference-interval.git
cd hel-indirect-reference-interval
pip install -r requirements.txt
```

## Quick Start

```bash
# Built-in mathematical & synthetic contamination self-test
python3 scripts/hel_core.py

# Single file analysis (auto-detects Chinese/English column names)
python3 scripts/analyze_hel.py \
  --input WBC.xlsx \
  --output ./hel_results \
  --age-min 18 --age-max 60 \
  --ref-lrl 3.5 --ref-url 9.5 \
  --stratify-dept \
  --save-pdf

# Batch analysis on a folder of .xlsx / .csv files
python3 scripts/analyze_hel.py --input ./lis_exports --output ./hel_batch_results
```

## Python API

```python
import numpy as np
from scripts.hel_core import fit_hel

res = fit_hel(values)  # 1D array of positive lab measurements
print(f"95% RIs: [{res.lrl:.2f}, {res.url:.2f}] | Grades: {res.grade_lrl}/{res.grade_url}")
print(res.summary_dict())
```

## Author & Contact

- **Haihong He** — Department of Clinical Laboratory, Shenzhen Hospital, Southern Medical University, Shenzhen, Guangdong, China
- **Email:** herotod83@smu.edu.cn
- **Funding:** None declared.

## Citation

If you use this algorithm or skill in research or clinical validation, please cite the accompanying *Clinical Chemistry* manuscript:

> He H. Haar-space envelope-checked γ-likelihood (HEL) for robust indirect reference interval estimation under unknown pathological contamination. *Clinical Chemistry* (submitted, 2026).

## License

MIT License — see [LICENSE](./LICENSE).
