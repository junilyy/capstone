# Default vs Optimal Fixed Latency Plots

이 디렉터리는 `plots/outlier_adjusted/summary_best_by_batch_kv_outlier_adjusted.csv`를 기준으로 생성했다.

비교 항목:
- FlashInfer default latency
- fixed split-K/KV tile 후보 중 optimal latency

`optimal_fixed_latency_ms_adjusted`는 outlier-adjusted speedup에서 역산했다.

```text
optimal_fixed_latency_ms_adjusted = default_latency_ms / adjusted_speedup
```

bs16처럼 best effective config가 default와 같은 경우 corrected/outlier-adjusted 기준으로 speedup=1.0, optimal latency=default latency로 둔다.

Files:
- `bs*_default_vs_fixed_optimal_latency.png`
- `all_batch_default_vs_fixed_optimal_latency.png`
- `default_vs_fixed_optimal_latency.csv`
- `batch_latency_summary.csv`
