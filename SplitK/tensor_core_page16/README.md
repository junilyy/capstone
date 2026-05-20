# Tensor Core Paged Decode Split-K Experiment

## 실행 내용
- FlashInfer `BatchDecodeWithPagedKVCacheWrapper`를 `use_tensor_cores=True`, `backend='fa2'`로 실행했다.
- 대상 설정은 Llama 3 8B decode 형태로 `num_qo_heads=32`, `num_kv_heads=8`, `head_dim=128`, `dtype=float16`이다.
- page size는 모든 실험에서 16으로 고정했다.
- KV length는 128부터 8192까지 128 stride로 sweep했다.
- target split-K 1..10을 `fixed_split_size = ceil(num_pages / target_split_k)`로 변환했고, 같은 actual split-K로 매핑되는 후보는 deduplicate했다.
- Tensor Core decode의 default split-K는 plan 이후 int workspace의 `kv_chunk_size_ptr` 값을 읽고 `ceil(num_pages / chunk_pages)`로 계산했다.

## 환경
- python: /root/venv/bin/python
- torch: 2.5.1+cu121
- cuda: 12.1
- flashinfer_file: /root/flashinfer/flashinfer/__init__.py
- flashinfer_version: 0.6.7
- flashinfer_git_commit: 493ad0a57d40e637f3fafb615930c8dceca071f2
- gpu_name: NVIDIA GeForce RTX 3090
- gpu_capability: (8, 6)
- gpu_sm_count: 82
- page_size: 16
- batch_sizes: [1, 2, 4, 8, 16]
- kv_lengths: 128..8192 step 128
- target_split_k: 1..10
- num_qo_heads: 32
- num_kv_heads: 8
- head_dim: 128
- dtype: float16
- warmup: 20
- repeat: 50
- workspace_mb: 512

## 배치별 요약
- bs1: mean speedup=1.0468x, max=1.9467x at KV=128 (best actual split-K=4), min=0.9967x at KV=2560; dominant best actual split-K=8, default actual split-K range=1..20.
- bs2: mean speedup=1.0279x, max=1.1086x at KV=256 (best actual split-K=1), min=1.0022x at KV=1280; dominant best actual split-K=4, default actual split-K range=1..10.
- bs4: mean speedup=1.0375x, max=1.1058x at KV=384 (best actual split-K=1), min=1.0057x at KV=128; dominant best actual split-K=1, default actual split-K range=1..5.
- bs8: mean speedup=1.0378x, max=1.1049x at KV=512 (best actual split-K=1), min=1.0101x at KV=7808; dominant best actual split-K=1, default actual split-K range=1..2.
- bs16: mean speedup=1.0010x, max=1.0270x at KV=128 (best actual split-K=1), min=0.9925x at KV=2048; dominant best actual split-K=1, default actual split-K range=1..1.

## 산출물
- 각 `bs*/raw_benchmark.csv`: default와 fixed split-K 개별 측정 결과
- 각 `bs*/summary.csv`: KV length별 default와 best fixed 비교
- 각 `bs*/default_vs_best_fixed_splitk.png`: 요청한 2단 plot
- `all_summary.csv`: 모든 batch size summary 병합본
- `errors.json`: 실패 또는 skip된 케이스가 있으면 기록

## 해석 주의
- 여기서 fixed 설정은 Tensor Core path의 `fixed_split_size`이며 직접적인 `fixed_split_k` API가 아니다.
- `actual_split_k = ceil(num_pages / fixed_split_size)`를 최종 지표로 사용했다.
- default actual split-K는 FlashInfer plan이 생성한 KV chunk size를 workspace에서 읽어 계산했다.
- 실패/skip 케이스는 없었다.
