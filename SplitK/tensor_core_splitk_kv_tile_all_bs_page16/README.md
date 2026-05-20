# Tensor Core Split-K + KV Tile Overall-Best Experiment

## Purpose
Tensor Core paged decode attention에서 split-K와 KV tile을 함께 조정했을 때 FlashInfer default 대비 개선 가능성을 확인한다.

## Conditions
- `use_tensor_cores=True`, `backend='fa2'`
- page size = 16
- batch size = 1, 2, 4, 8, 16
- model = Llama3 8B (`num_qo_heads=32`, `num_kv_heads=8`, `head_dim=128`)
- KV length = 128~8192 stride 128
- split-K target candidates = 1~10, converted to `fixed_split_size = ceil(num_pages / target_split_k)`
- KV tile candidates = 64, 128. Template candidates 256 and 512 were excluded because they fail dynamic shared-memory launch on RTX 3090.

## Best Selection
Best is selected from FlashInfer default plus all custom candidates. If default is fastest, `best_mode=default`, `speedup=1.0`, and the best split-K/KV tile lines overlap the default lines.

## Default KV Tile
FlashInfer does not expose Tensor Core FA2 default `CTA_TILE_KV` in `plan_info`. The script infers it by reproducing `/root/flashinfer/include/flashinfer/attention/prefill.cuh` dispatch: `CTA_TILE_KV = NUM_MMA_KV * NUM_WARPS_KV * 16`, with `NUM_MMA_KV` chosen from register and dynamic shared-memory limits. For this Llama3 8B setup on RTX 3090 the inferred default KV tile is 64.

## Environment
- python: /root/venv/bin/python
- torch: 2.5.1+cu121
- cuda: 12.1
- flashinfer_source: /root/flashinfer
- flashinfer_file: /root/flashinfer/flashinfer/__init__.py
- flashinfer_version: 0.6.7
- flashinfer_git_commit: 493ad0a57d40e637f3fafb615930c8dceca071f2
- gpu_name: NVIDIA GeForce RTX 3090
- gpu_capability: (8, 6)
- page_size: 16
- batch_sizes: [1, 2, 4, 8, 16]
- kv_lengths: 128..8192 step 128
- target_split_k: 1..10
- kv_tile_candidates: [64, 128]
- num_qo_heads: 32
- num_kv_heads: 8
- head_dim: 128
- dtype: float16
- warmup: 100
- repeat: 100

## Result Summary
- bs1: mean speedup=1.0322x, max=1.5094x at KV=896, best_mode counts default/custom=13/51, best split-K range=1..20, best KV tiles=[64, 128].
- bs2: mean speedup=1.0200x, max=1.1093x at KV=512, best_mode counts default/custom=3/61, best split-K range=1..10, best KV tiles=[64, 128].
- bs4: mean speedup=1.0311x, max=1.1072x at KV=256, best_mode counts default/custom=1/63, best split-K range=1..2, best KV tiles=[64, 128].
- bs8: mean speedup=1.0334x, max=1.1101x at KV=384, best_mode counts default/custom=1/63, best split-K range=1..1, best KV tiles=[64, 128].
- bs16: mean speedup=1.0003x, max=1.0071x at KV=384, best_mode counts default/custom=59/5, best split-K range=1..1, best KV tiles=[64].

## Outputs
- `raw_results.csv`
- `summary_best_by_batch_kv.csv`
- `plots/bs{1,2,4,8,16}_splitk_kv_tile_overall_best.png`
- `plots/all_batch_splitk_kv_tile_overall_best.png`
- `plots/all_batch_speedup_overall_best.png`
- errors/skips: 0 entries in `errors.json`.
