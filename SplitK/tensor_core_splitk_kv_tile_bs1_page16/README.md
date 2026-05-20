# Tensor Core Split-K + KV Tile Experiment

## Purpose
Tensor Core paged decode attention에서 split-K와 KV tile setting을 함께 조정했을 때 FlashInfer default 대비 성능 개선 가능성을 확인한다.

## Fixed Conditions
- batch size = 1
- page size = 16
- model = Llama3 8B (`num_qo_heads=32`, `num_kv_heads=8`, `head_dim=128`)
- KV length = 128~8192 stride 128
- `use_tensor_cores=True`, `backend='fa2'`

## Split-K Control
`fixed_split_size`를 page 단위로 전달해서 actual split-K를 간접 제어했다. 기록한 값은 `actual_split_k = ceil(num_pages / fixed_split_size)`이며, 실행 후 workspace의 `kv_chunk_size_ptr`에서 읽은 chunk 크기로 다시 계산했다.

## KV Tile Candidates
- Tensor Core decode wrapper는 `/root/flashinfer/flashinfer/decode.py`에서 FA2 prefill module을 호출한다.
- KV tile은 `/root/flashinfer/include/flashinfer/attention/prefill.cuh`의 `CTA_TILE_KV = NUM_MMA_KV * NUM_WARPS_KV * 16`이 실질적인 KV 방향 tile이다.
- 로컬 FlashInfer 패치가 `FLASHINFER_FORCE_CTA_TILE_KV`를 읽어 `NUM_MMA_KV` dispatch를 강제한다.
- batch decode q 길이 1, Llama3 8B GQA group 4에서는 plan의 `cta_tile_q=16`, `NUM_WARPS_KV=4`가 된다.
- template dispatch상 `NUM_MMA_KV` 1/2/4/8은 `CTA_TILE_KV` `[64, 128, 256, 512]`에 해당하지만, 256/512는 현재 GPU에서 dynamic shared memory launch가 `invalid argument`로 실패해 실제 sweep 후보는 `[64, 128]`로 제한했다.
- FlashInfer default 내부 KV tile은 별도 API/plan_info에 노출되지 않아 `default_internal`로 기록했다.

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
- batch_size: 1
- kv_lengths: 128..8192 step 128
- target_split_k: 1..10
- num_qo_heads: 32
- num_kv_heads: 8
- head_dim: 128
- dtype: float16
- warmup: 20
- repeat: 50
- kv_tile_candidates: [64, 128]
- discovered_cta_tile_q: 16

## Result Summary
- mean speedup: 1.0646x
- max speedup: 1.8236x at KV=128 with actual split-K=1, fixed_split_size=8, KV tile=64
- speedup > 1.0 points: 61 / 64
- best actual split-K range: 1..10
- best KV tile values used: [64, 128]
- short KV range 128~1024: mean speedup 1.1700x, best split-K usually 1, KV tile usually 64.
- mid KV range 1152~4096: mean speedup 1.0289x, best split-K usually 7 or 8, KV tile usually 64.
- long KV range 4224~8192: mean speedup 1.0652x, best split-K usually 7, KV tile usually 64.
- Compared with the earlier split-K only run in `SplitK/tensor_core_page16/bs1/summary.csv`, split-K + KV tile had higher mean speedup (1.0646x vs 1.0468x) and was better at 49 / 64 KV lengths, although the earlier split-only run had the single highest point at KV=128.

## Outputs
- `raw_results.csv`
- `summary_best_by_kv_length.csv`
- `plots/bs1_splitk_kv_tile_best.png`
- `plots/bs1_best_splitk_by_kv_length.png`
- `plots/bs1_best_kv_tile_by_kv_length.png`
- `plots/bs1_speedup_by_kv_length.png`
- optional heatmaps: `plots/bs1_heatmap_kv*.png`

## Notes
- CUDA Core decode의 `FLASHINFER_FORCE_DECODE_KV_TILE`가 아니라 Tensor Core FA2 경로의 `FLASHINFER_FORCE_CTA_TILE_KV`를 사용했다.
- KV tile override는 Python 변수만 추가한 것이 아니라 C++ dispatch 전에 env var를 읽어 kernel template parameter `NUM_MMA_KV`를 바꾸는 경로다.
- errors/skips: none.

## Batch-wise Geomean Speedup

For each batch size, speedup was computed as default latency divided by overall best latency.
The overall best candidate includes both FlashInfer default and custom split-K + KV tile settings.
Geometric mean was used to summarize speedup across KV lengths because speedup is a ratio metric.

- Input source: `SplitK/tensor_core_splitk_kv_tile_all_bs_page16/summary_best_by_batch_kv.csv`
- KV lengths per batch size: 64

| Batch size | Geomean speedup | Median speedup | Max speedup |
|---:|---:|---:|---:|
| 1 | 1.0530 | 1.0545 | 1.3554 |
| 2 | 1.0635 | 1.0564 | 1.4145 |
| 4 | 1.0664 | 1.0630 | 1.1239 |
| 8 | 1.0675 | 1.0511 | 1.8248 |
| 16 | 1.0153 | 1.0122 | 1.0606 |
