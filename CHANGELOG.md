# Changelog

## v1.0.0 (2026-12-26)
- Initial public release of the **HEL间接法构建参考区间** (`hel-indirect-reference-interval`) agent skill.
- Added standalone core statistical engine `scripts/hel_core.py` (Haar log-space Box–Cox core, conditional bilateral wing deconvolution, scale-invariant γ-divergence profiling, outward homotopy continuation with Warwick–Jones AMSE selection, analytical sandwich covariance + delta-method CIs, and Grade A/B/C asymmetric 4-dimensional reliability gating).
- Added production CLI `scripts/analyze_hel.py` with bilingual column auto-detection, age/sex/department handling, optional direct-RI Bias Ratio comparison, color-coded Excel/CSV/JSON export, and 4-panel PNG/vector-PDF diagnostic figures.
- Added complete mathematical reference and grading criteria in `references/algorithm_and_grading.md`.
