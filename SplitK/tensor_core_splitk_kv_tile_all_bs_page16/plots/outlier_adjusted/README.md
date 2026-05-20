# Outlier-adjusted plots

Inputs:
- `../summary_best_by_batch_kv_corrected.csv`
- `../outlier_verification_summary.csv` when available

Method:
1. Start from the corrected summary where same effective config as default is clamped to speedup 1.0.
2. Replace targeted verification points with the median speedup from repeated remeasurement.
3. Apply a conservative local Hampel filter to remaining isolated speedup outliers only when robust z-score > 4 and absolute deviation > 0.035.
4. Keep raw and original corrected results unchanged; this directory is for presentation/diagnostic plots.

Files:
- `summary_best_by_batch_kv_outlier_adjusted.csv`
- `adjusted_points.csv`
- `bs*_splitk_kv_tile_outlier_adjusted.png`
- `all_batch_speedup_outlier_adjusted.png`
- `all_batch_splitk_kv_tile_outlier_adjusted.png`
