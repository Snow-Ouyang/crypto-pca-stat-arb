# Legacy (original version of this repository, unchanged)

This folder keeps the original pipeline, reports and README figures as they were before the 2026-11 audit.

**Do not use the headline numbers in these reports.** The "advanced PCA + optimizer, Sharpe 2.91 / net equity 2.82"
result came from a backtest bug: when a held coin's row was missing from the signal panel, the engine closed the position
at the last signal price instead of the real close. Fixed, the same configuration gives Sharpe 0.27 (same-bar fill)
and −0.41 (next-bar fill). See `docs/BUG_AUDIT_zh.md` and the main README.

The paths inside these scripts still refer to the old layout (`scripts/`, `reports/`, `data/processed/final_pipeline/`).
