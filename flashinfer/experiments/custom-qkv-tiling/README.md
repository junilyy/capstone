# GitHub Sharing Guide

이 문서는 수정한 FlashInfer 코드와 custom tiling benchmark를 GitHub에 공유하고, 다른 사람이 같은 실험을 재현하는 방법을 정리한 가이드입니다.

## 현재 실험의 핵심

- 기준 FlashInfer upstream commit: `074e163c`
- 수정된 FlashInfer 파일:
  - `include/flashinfer/attention/prefill.cuh`
  - `include/flashinfer/utils.cuh`
- 주요 변경:
  - `FLASHINFER_FORCE_CTA_TILE_Q`로 prefill FA2의 Q tile 강제 선택
  - `FLASHINFER_FORCE_CTA_TILE_KV` 또는 `FLASHINFER_FORCE_NUM_MMA_KV`로 KV tile/NUM_MMA_KV 강제 선택
  - `DISPATCH_CTA_TILE_Q`가 더 다양한 Q tile 값을 받을 수 있도록 확장
  - single prefill, ragged batch prefill, paged batch prefill dispatch 모두 forced KV tile 경로를 타도록 변경

주의: 우리가 기존에 돌린 FlashAttention vs FlashInfer prefill benchmark는 paged attention 비교가 아니라 dense/single prefill 또는 ragged KV prefill 비교입니다.

## 추천 GitHub 구조

가장 깔끔한 방식은 FlashInfer를 fork한 뒤, fork 안에 실험 스크립트를 함께 넣는 것입니다.

```text
flashinfer/
  include/flashinfer/...
  experiments/custom-qkv-tiling/
    benchmark_custom_qkv_tiling.py
    README.md
```

이렇게 하면 사용자가 fork 하나만 clone해서 빌드하고 실험을 돌릴 수 있습니다.

## 업로드 절차

1. GitHub에서 `flashinfer-ai/flashinfer`를 fork합니다.

2. 로컬 FlashInfer repo의 remote를 본인 fork로 바꿉니다.

```bash
cd /root/flashinfer
git remote rename origin upstream
git remote add origin https://github.com/<YOUR_GITHUB_ID>/flashinfer.git
```

3. 실험 스크립트를 fork 안으로 복사합니다.

```bash
mkdir -p experiments/custom-qkv-tiling
cp /root/flashinfervsflashattention/benchmark_custom_qkv_tiling.py experiments/custom-qkv-tiling/
cp /root/flashinfervsflashattention/GITHUB_SHARING.md experiments/custom-qkv-tiling/README.md
```

4. 변경사항을 확인하고 commit/push합니다.

```bash
git status
git diff --stat
git add include/flashinfer/attention/prefill.cuh \
        include/flashinfer/utils.cuh \
        experiments/custom-qkv-tiling/
git commit -m "Add custom prefill Q/KV tiling controls"
git push -u origin custom-prefill-tiling
```

5. GitHub에서 branch URL을 공유합니다.

```text
https://github.com/<YOUR_GITHUB_ID>/flashinfer/tree/custom-prefill-tiling
```

## 실행 방법

아래는 README에 넣으면 좋은 최소 재현 명령입니다.

```bash
git clone --recursive https://github.com/<YOUR_GITHUB_ID>/flashinfer.git
cd flashinfer
git checkout custom-prefill-tiling

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

# FlashInfer dependencies and editable local build
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation -e . -v

# Benchmark dependencies
python -m pip install flash-attn pandas matplotlib
```

GPU 환경에서 import가 되는지 확인합니다.

```bash
python - <<'PY'
import torch
from flashinfer import prefill
print("cuda:", torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0))
print("flashinfer prefill import: ok")
PY
```

빠른 smoke test:

```bash
python experiments/custom-qkv-tiling/benchmark_custom_qkv_tiling.py \
  --model llama3_8b \
  --seq-start 1024 \
  --seq-end 1024 \
  --seq-step 128 \
  --warmup 2 \
  --repeat 3 \
  --output-dir ./results/smoke_llama3_8b
```

논문/발표용에 가까운 반복 수:

```bash
python experiments/custom-qkv-tiling/benchmark_custom_qkv_tiling.py \
  --model llama3_8b \
  --seq-start 1024 \
  --seq-end 8192 \
  --seq-step 128 \
  --warmup 100 \
  --repeat 100 \
  --output-dir ./results/llama3_8b_w100_r100
```

다른 모델 스펙 예시:

```bash
for model in llama3_8b llama3_70b mistral_7b llama2_7b qwen2_5_7b qwen2_5_32b; do
  python experiments/custom-qkv-tiling/benchmark_custom_qkv_tiling.py \
    --model "$model" \
    --seq-start 1024 \
    --seq-end 8192 \
    --seq-step 128 \
    --warmup 100 \
    --repeat 100 \
    --output-dir "./results/${model}_w100_r100"
done
```

## 직접 tile 하나만 강제해서 확인하기

benchmark 스크립트는 내부에서 여러 tile 조합을 sweep하지만, 수동으로 FlashInfer 호출을 실험하고 싶다면 환경변수를 지정하면 됩니다.

```bash
export FLASHINFER_FORCE_CTA_TILE_Q=128
export FLASHINFER_FORCE_CTA_TILE_KV=64

python - <<'PY'
import torch
from flashinfer import prefill

S, Hq, Hkv, D = 1024, 32, 8, 128
q = torch.randn(S, Hq, D, device="cuda", dtype=torch.float16)
k = torch.randn(S, Hkv, D, device="cuda", dtype=torch.float16)
v = torch.randn(S, Hkv, D, device="cuda", dtype=torch.float16)
out = prefill.single_prefill_with_kv_cache(q, k, v, causal=True, kv_layout="NHD")
print(out.shape)
PY
```

환경변수를 지우면 FlashInfer 기본 heuristic으로 돌아갑니다.

```bash
unset FLASHINFER_FORCE_CTA_TILE_Q
unset FLASHINFER_FORCE_CTA_TILE_KV
unset FLASHINFER_FORCE_NUM_MMA_KV
```

## 결과 파일

각 output directory에는 다음 파일들이 생성됩니다.

- `custom_qkv_tiling_latency.csv`: 모든 tile 조합의 latency raw table
- `custom_qkv_tiling_speedup_summary.csv`: default 대비 speedup 요약
- `custom_qkv_tiling_latency_8panels.png`: Q tile별 latency plot
- `custom_qkv_tiling_latency_q*.png`: Q tile별 개별 plot

CSV의 주요 column:

- `tile_label`: `default` 또는 `Q{q_tile}_KV{kv_tile}`
- `median_ms`, `mean_ms`, `p95_ms`: latency
- `speedup_vs_default_median`: default median latency / custom median latency
- `status`, `error`: 해당 tile 조합 실행 성공 여부

## README에 적어두면 좋은 실험 조건

공유할 때는 아래 정보를 같이 적는 것이 좋습니다.

- GPU 이름과 CUDA 버전
- PyTorch 버전
- FlashInfer fork branch/commit hash
- FlashAttention 버전
- benchmark command 전체
- warmup/repeat 값
- dtype
- 이 실험이 paged attention 실험인지 아닌지

예:

```text
GPU: NVIDIA A100-SXM4-80GB
CUDA: 12.x
PyTorch: 2.x
FlashInfer: <YOUR_GITHUB_ID>/flashinfer@<commit>
FlashAttention: <version>
Benchmark: single_prefill_with_kv_cache, not paged attention
warmup/repeat: 100/100
dtype: float16
```
