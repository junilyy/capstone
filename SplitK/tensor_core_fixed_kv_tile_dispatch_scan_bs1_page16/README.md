# Tensor Core Fixed KV Tile Dispatch Scan

## Purpose
Tensor Core paged decode attention에서 KV tile dispatch 후보를 8의 배수 8~128까지 시도하고, split-K는 FlashInfer default heuristic 그대로 둔 상태에서 fixed KV tile 성능을 비교했다.

## Fixed Conditions
- batch size = 1
- page size = 16
- KV length = 128~8192 stride 128
- model setting = Llama3 8B (`num_qo_heads=32`, `num_kv_heads=8`, `head_dim=128`)
- `use_tensor_cores=True`, `backend='fa2'`
- split-K = default; `fixed_split_size`/`fixed_split_k`를 사용하지 않음

## Dispatch Extension
- Tensor Core decode wrapper는 `flashinfer/decode.py`에서 FA2 batch prefill module을 호출한다.
- 실질 KV tile은 `include/flashinfer/attention/prefill.cuh`의 `CTA_TILE_KV = NUM_MMA_KV * NUM_WARPS_KV * 16`이다.
- `FLASHINFER_FORCE_CTA_TILE_KV`를 읽어 `NUM_MMA_KV`를 강제하는 기존 훅을 사용했다.
- `include/flashinfer/utils.cuh`의 `DISPATCH_NUM_MMA_KV`를 수정해서 강제 모드에서는 `NUM_MMA_KV=1..8`을 정확히 dispatch하게 했다. 기존처럼 3/5/6/7이 2/4로 내려가는 silent fallback을 제거했다.
- `include/flashinfer/attention/prefill.cuh`도 요청 KV tile이 현재 Tensor Core tile granularity에 맞지 않으면 default로 조용히 되돌아가지 않고 실패하도록 바꿨다.
- 이 조건에서 발견된 `cta_tile_q=16`, `NUM_WARPS_KV=4`라서 Tensor Core MMA granularity는 `NUM_WARPS_KV*16=64` tokens이다.
- 따라서 8~128 후보를 모두 시도했지만 실제 compile-time template으로 표현 가능한 값은 64와 128뿐이다. 나머지는 Tensor Core MMA granularity 때문에 `compile_failed`로 기록했다.
- FlashInfer default 내부 KV tile은 plan info/API로 노출되지 않아 `default_internal`로 기록했고, top plot에는 best fixed KV tile만 표시했다.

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
- batch_size: 1
- page_size: 16
- kv_lengths: 128..8192 step 128
- kv_tile_candidates: [8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128]
- num_qo_heads: 32
- num_kv_heads: 8
- head_dim: 128
- dtype: float16
- warmup: 20
- repeat: 50
- discovered_cta_tile_q: 16
- discovered_mma_tile_kv: 64

## Feasibility
- successful candidates: [64, 128]
- failed candidates: [8, 16, 24, 32, 40, 48, 56, 72, 80, 88, 96, 104, 112, 120]
- failure pattern: candidates not divisible by the discovered 64-token Tensor Core KV MMA unit cannot map to integer `NUM_MMA_KV`.

## Result Summary
- mean speedup: 1.0004x
- median speedup: 1.0015x
- max speedup: 1.0319x at KV=5632 with fixed KV tile=64
- speedup > 1.0 points: 37 / 64
- best fixed KV tile values used: [64, 128]
- short KV (<=1024) mean speedup: 0.9856x
- long KV (>=4096) mean speedup: 1.0098x

## Outputs
- `kv_tile_feasibility.csv`
- `raw_results.csv`
- `summary_best_by_kv_length.csv`
- `plots/fixed_kv_tile_best_vs_default.png`
- `plots/fixed_kv_tile_speedup_only.png`
- `plots/best_fixed_kv_tile_only.png`
- optional per-length latency bars: `plots/fixed_kv_tile_latency_bar_kv*.png`

## Notes
- Measurement uses CUDA events with warmup/repeat and explicit CUDA synchronization.
- Correctness compares each fixed KV tile output against FlashInfer default Tensor Core output on the same tensors.
- benchmark errors: 0 entries in `errors.json`.
