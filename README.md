# Capstone SplitK Results

This repository contains the modified FlashInfer source code and SplitK experiment results.

## Directory Layout

- `flashinfer/`: Full FlashInfer source tree with the decode-related changes used for the experiments.
- `SplitK/`: SplitK benchmark scripts, raw results, summaries, and plots.

## Main Result Directory

For the main tensor-core SplitK + KV tile experiment results, start here:

```text
SplitK/tensor_core_splitk_kv_tile_all_bs_page16/
```

Inside that directory:

- `raw_results.csv`: Full benchmark measurements.
- `summary_best_by_batch_kv.csv`: Best SplitK/KV-tile setting by batch size and KV length.
- `summary_best_by_batch_kv_corrected.csv`: Corrected summary table.
- `plots/`: Visualization outputs for the experiment.
- `plots/outlier_adjusted/`: Results and plots after outlier adjustment.
- `plots/default_vs_fixed_optimal_latency/`: Latency comparison between the default setting and the fixed optimal setting.

