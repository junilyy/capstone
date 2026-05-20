#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

os.environ["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"

import torch

import flashinfer
from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper


ROOT = Path(__file__).resolve().parent
PAGE_SIZE = 16
PREFILL_PLAN_INFO_NAMES = [
    "padded_batch_size",
    "total_num_rows",
    "total_num_rows_offset",
    "cta_tile_q",
    "request_indices_offset",
    "qo_tile_indices_offset",
    "kv_tile_indices_offset",
    "merge_indptr_offset",
    "o_indptr_offset",
    "kv_chunk_size_ptr_offset",
    "v_offset",
    "s_offset",
    "block_valid_mask_offset",
    "enable_cuda_graph",
    "split_kv_enabled",
]


def parse_int_list(value: str) -> List[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def percentile(sorted_values: List[float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    idx = min(len(sorted_values) - 1, max(0, math.ceil(len(sorted_values) * q) - 1))
    return sorted_values[idx]


def cuda_event_stats_ms(fn, warmup: int, repeat: int) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times: List[float] = []
    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(float(start.elapsed_time(end)))

    sorted_times = sorted(times)
    return {
        "latency_ms": float(statistics.fmean(times)),
        "latency_median_ms": float(statistics.median(times)),
        "latency_min_ms": float(min(times)),
        "latency_p95_ms": float(percentile(sorted_times, 0.95)),
        "latency_max_ms": float(max(times)),
    }


def plan_info_dict(plan_info: Optional[Iterable[int]]) -> Dict[str, Optional[int]]:
    if plan_info is None:
        return {}
    values = [int(x) for x in plan_info]
    return {
        name: values[i] if i < len(values) else None
        for i, name in enumerate(PREFILL_PLAN_INFO_NAMES)
    }


def read_kv_chunk_size_tokens(wrapper: BatchDecodeWithPagedKVCacheWrapper) -> int:
    plan = plan_info_dict(getattr(wrapper, "_plan_info", None))
    offset = int(plan.get("kv_chunk_size_ptr_offset") or 0)
    if offset < 0:
        return 0
    value = wrapper._int_workspace_buffer[offset : offset + 4].view(torch.int32).cpu()
    return int(value[0].item())


def make_inputs(
    batch_size: int,
    kv_len: int,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_pages = math.ceil(kv_len / PAGE_SIZE)
    total_pages = batch_size * num_pages
    q = torch.randn(batch_size, num_qo_heads, head_dim, dtype=dtype, device=device)
    kv_cache = torch.randn(
        total_pages,
        2,
        PAGE_SIZE,
        num_kv_heads,
        head_dim,
        dtype=dtype,
        device=device,
    )
    indptr = torch.tensor(
        [i * num_pages for i in range(batch_size + 1)], dtype=torch.int32, device=device
    )
    indices = torch.arange(total_pages, dtype=torch.int32, device=device)
    last_page_len = torch.full(
        (batch_size,), (kv_len - 1) % PAGE_SIZE + 1, dtype=torch.int32, device=device
    )
    return q, kv_cache, indptr, indices, last_page_len


def make_wrapper(
    workspace_mb: int,
    indptr: torch.Tensor,
    indices: torch.Tensor,
    last_page_len: torch.Tensor,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    fixed_split_size: Optional[int],
    disable_split_kv: bool = False,
) -> BatchDecodeWithPagedKVCacheWrapper:
    workspace = torch.empty(workspace_mb * 1024 * 1024, dtype=torch.uint8, device=indptr.device)
    wrapper = BatchDecodeWithPagedKVCacheWrapper(
        workspace,
        "NHD",
        use_tensor_cores=True,
        backend="fa2",
    )
    if not wrapper.use_tensor_cores:
        raise RuntimeError("expected Tensor Core path, but wrapper.use_tensor_cores is False")
    wrapper.plan(
        indptr,
        indices,
        last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        PAGE_SIZE,
        pos_encoding_mode="NONE",
        q_data_type=dtype,
        kv_data_type=dtype,
        o_data_type=dtype,
        fixed_split_size=fixed_split_size,
        disable_split_kv=disable_split_kv,
    )
    if not wrapper.use_tensor_cores or wrapper._backend != "fa2":
        raise RuntimeError(f"expected Tensor Core FA2 path, got backend={wrapper._backend}")
    return wrapper


def actual_split_from_chunk(num_pages: int, kv_chunk_size_tokens: int) -> int:
    if kv_chunk_size_tokens <= 0:
        return 1
    chunk_pages = max(1, math.ceil(kv_chunk_size_tokens / PAGE_SIZE))
    return max(1, math.ceil(num_pages / chunk_pages))


def fixed_candidates(num_pages: int, max_target_split_k: int) -> List[Dict[str, int]]:
    by_actual: Dict[int, Dict[str, int]] = {}
    for target in range(1, max_target_split_k + 1):
        fixed_split_size = max(1, math.ceil(num_pages / target))
        actual = max(1, math.ceil(num_pages / fixed_split_size))
        if actual not in by_actual:
            by_actual[actual] = {
                "target_split_k": target,
                "fixed_split_size": fixed_split_size,
                "actual_split_k": actual,
            }
    return [by_actual[k] for k in sorted(by_actual)]


def run_one(
    batch_size: int,
    kv_len: int,
    run_type: str,
    target_split_k: Optional[int],
    fixed_split_size: Optional[int],
    expected_actual_split_k: Optional[int],
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    indptr: torch.Tensor,
    indices: torch.Tensor,
    last_page_len: torch.Tensor,
    args: argparse.Namespace,
    dtype: torch.dtype,
) -> Dict[str, object]:
    num_pages = math.ceil(kv_len / PAGE_SIZE)
    wrapper = make_wrapper(
        args.workspace_mb,
        indptr,
        indices,
        last_page_len,
        args.num_qo_heads,
        args.num_kv_heads,
        args.head_dim,
        dtype,
        fixed_split_size,
    )
    plan = plan_info_dict(wrapper._plan_info)
    kv_chunk_size_tokens = read_kv_chunk_size_tokens(wrapper)
    measured_actual_split_k = actual_split_from_chunk(num_pages, kv_chunk_size_tokens)
    stats = cuda_event_stats_ms(lambda: wrapper.run(q, kv_cache), args.warmup, args.repeat)
    tokens_per_s = (batch_size * 1000.0) / stats["latency_ms"] if stats["latency_ms"] > 0 else float("nan")
    row: Dict[str, object] = {
        "batch_size": batch_size,
        "kv_length": kv_len,
        "page_size": PAGE_SIZE,
        "num_pages": num_pages,
        "run_type": run_type,
        "target_split_k": "" if target_split_k is None else target_split_k,
        "fixed_split_size": "" if fixed_split_size is None else fixed_split_size,
        "actual_split_k": measured_actual_split_k,
        "expected_actual_split_k": "" if expected_actual_split_k is None else expected_actual_split_k,
        "kv_chunk_size_tokens": kv_chunk_size_tokens,
        "kv_chunk_size_pages": max(1, math.ceil(kv_chunk_size_tokens / PAGE_SIZE))
        if kv_chunk_size_tokens > 0
        else "",
        "throughput_decode_tokens_per_s": tokens_per_s,
        "status": "ok",
        **stats,
        **plan,
    }
    return row


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_rows(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    by_key: Dict[Tuple[int, int], List[Dict[str, object]]] = {}
    for row in rows:
        if row.get("status") == "ok":
            by_key.setdefault((int(row["batch_size"]), int(row["kv_length"])), []).append(row)

    summary: List[Dict[str, object]] = []
    for (batch_size, kv_len), group in sorted(by_key.items()):
        defaults = [r for r in group if r["run_type"] == "default"]
        fixed = [r for r in group if r["run_type"] == "fixed"]
        if not defaults or not fixed:
            continue
        default = min(defaults, key=lambda r: float(r["latency_ms"]))
        best = min(fixed, key=lambda r: float(r["latency_ms"]))
        default_latency = float(default["latency_ms"])
        best_latency = float(best["latency_ms"])
        summary.append(
            {
                "batch_size": batch_size,
                "kv_length": kv_len,
                "page_size": PAGE_SIZE,
                "num_pages": int(default["num_pages"]),
                "default_latency_ms": default_latency,
                "default_latency_median_ms": float(default["latency_median_ms"]),
                "default_actual_split_k": int(default["actual_split_k"]),
                "default_kv_chunk_size_pages": default["kv_chunk_size_pages"],
                "best_fixed_latency_ms": best_latency,
                "best_fixed_latency_median_ms": float(best["latency_median_ms"]),
                "best_fixed_actual_split_k": int(best["actual_split_k"]),
                "best_fixed_target_split_k": int(best["target_split_k"]),
                "best_fixed_split_size": int(best["fixed_split_size"]),
                "best_fixed_kv_chunk_size_pages": best["kv_chunk_size_pages"],
                "speedup": default_latency / best_latency if best_latency > 0 else float("nan"),
            }
        )
    return summary


def plot_batch(summary: List[Dict[str, object]], batch_size: int, out_path: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.DataFrame(summary)
    df = df[df["batch_size"] == batch_size].sort_values("kv_length")
    if df.empty:
        return

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(
        df["kv_length"],
        df["default_actual_split_k"],
        color="black",
        linestyle="--",
        linewidth=1.6,
        label="FlashInfer default actual split-K",
    )
    axes[0].plot(
        df["kv_length"],
        df["best_fixed_actual_split_k"],
        color="#2563eb",
        marker="o",
        markersize=3.0,
        linewidth=1.4,
        label="Best fixed actual split-K",
    )
    axes[0].set_ylabel("split-K count")
    axes[0].set_title(f"Default vs best fixed split-K by KV length (batch size = {batch_size})")
    axes[0].legend()

    axes[1].plot(
        df["kv_length"],
        df["speedup"],
        color="#16a34a",
        marker="o",
        markersize=3.0,
        linewidth=1.4,
        label="default latency / best fixed latency",
    )
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    axes[1].set_xlabel("KV length")
    axes[1].set_ylabel("speedup")
    axes[1].set_title(
        f"Speedup of best fixed split-K over FlashInfer default (batch size = {batch_size})"
    )
    axes[1].legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def collect_env(args: argparse.Namespace) -> Dict[str, object]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd="/root/flashinfer", text=True
        ).strip()
    except Exception:
        commit = None
    return {
        "python": sys.executable,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "flashinfer_file": getattr(flashinfer, "__file__", None),
        "flashinfer_version": getattr(flashinfer, "__version__", None),
        "flashinfer_git_commit": commit,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_capability": torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None,
        "gpu_sm_count": torch.cuda.get_device_properties(0).multi_processor_count
        if torch.cuda.is_available()
        else None,
        "page_size": PAGE_SIZE,
        "batch_sizes": args.batch_sizes,
        "kv_lengths": f"{args.kv_start}..{args.kv_end} step {args.kv_step}",
        "target_split_k": f"1..{args.max_target_split_k}",
        "num_qo_heads": args.num_qo_heads,
        "num_kv_heads": args.num_kv_heads,
        "head_dim": args.head_dim,
        "dtype": args.dtype,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "workspace_mb": args.workspace_mb,
    }


def dominant(values: List[int]) -> int:
    counts: Dict[int, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def write_readme(
    root: Path,
    all_summary: List[Dict[str, object]],
    env: Dict[str, object],
    errors: List[Dict[str, object]],
) -> None:
    lines = [
        "# Tensor Core Paged Decode Split-K Experiment",
        "",
        "## 실행 내용",
        "- FlashInfer `BatchDecodeWithPagedKVCacheWrapper`를 `use_tensor_cores=True`, `backend='fa2'`로 실행했다.",
        "- 대상 설정은 Llama 3 8B decode 형태로 `num_qo_heads=32`, `num_kv_heads=8`, `head_dim=128`, `dtype=float16`이다.",
        "- page size는 모든 실험에서 16으로 고정했다.",
        "- KV length는 128부터 8192까지 128 stride로 sweep했다.",
        "- target split-K 1..10을 `fixed_split_size = ceil(num_pages / target_split_k)`로 변환했고, 같은 actual split-K로 매핑되는 후보는 deduplicate했다.",
        "- Tensor Core decode의 default split-K는 plan 이후 int workspace의 `kv_chunk_size_ptr` 값을 읽고 `ceil(num_pages / chunk_pages)`로 계산했다.",
        "",
        "## 환경",
    ]
    for key, value in env.items():
        lines.append(f"- {key}: {value}")

    lines += ["", "## 배치별 요약"]
    for bs in sorted({int(r["batch_size"]) for r in all_summary}):
        rows = [r for r in all_summary if int(r["batch_size"]) == bs]
        speedups = [float(r["speedup"]) for r in rows]
        best_splits = [int(r["best_fixed_actual_split_k"]) for r in rows]
        default_splits = [int(r["default_actual_split_k"]) for r in rows]
        best_row = max(rows, key=lambda r: float(r["speedup"]))
        worst_row = min(rows, key=lambda r: float(r["speedup"]))
        lines += [
            f"- bs{bs}: mean speedup={statistics.fmean(speedups):.4f}x, "
            f"max={float(best_row['speedup']):.4f}x at KV={best_row['kv_length']} "
            f"(best actual split-K={best_row['best_fixed_actual_split_k']}), "
            f"min={float(worst_row['speedup']):.4f}x at KV={worst_row['kv_length']}; "
            f"dominant best actual split-K={dominant(best_splits)}, "
            f"default actual split-K range={min(default_splits)}..{max(default_splits)}.",
        ]

    lines += [
        "",
        "## 산출물",
        "- 각 `bs*/raw_benchmark.csv`: default와 fixed split-K 개별 측정 결과",
        "- 각 `bs*/summary.csv`: KV length별 default와 best fixed 비교",
        "- 각 `bs*/default_vs_best_fixed_splitk.png`: 요청한 2단 plot",
        "- `all_summary.csv`: 모든 batch size summary 병합본",
        "- `errors.json`: 실패 또는 skip된 케이스가 있으면 기록",
        "",
        "## 해석 주의",
        "- 여기서 fixed 설정은 Tensor Core path의 `fixed_split_size`이며 직접적인 `fixed_split_k` API가 아니다.",
        "- `actual_split_k = ceil(num_pages / fixed_split_size)`를 최종 지표로 사용했다.",
        "- default actual split-K는 FlashInfer plan이 생성한 KV chunk size를 workspace에서 읽어 계산했다.",
    ]
    if errors:
        lines.append(f"- 실패/skip 케이스 {len(errors)}개가 있었다. `errors.json`을 확인하면 된다.")
    else:
        lines.append("- 실패/skip 케이스는 없었다.")
    root.joinpath("README.md").write_text("\n".join(lines) + "\n")


def run_batch(args: argparse.Namespace, batch_size: int, dtype: torch.dtype, device: torch.device) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    out_dir = ROOT / f"bs{batch_size}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []
    errors: List[Dict[str, object]] = []
    kv_lengths = list(range(args.kv_start, args.kv_end + 1, args.kv_step))

    for idx, kv_len in enumerate(kv_lengths, 1):
        print(f"[bs{batch_size}] {idx}/{len(kv_lengths)} KV={kv_len}", flush=True)
        q, kv_cache, indptr, indices, last_page_len = make_inputs(
            batch_size,
            kv_len,
            args.num_qo_heads,
            args.num_kv_heads,
            args.head_dim,
            dtype,
            device,
        )
        try:
            rows.append(
                run_one(
                    batch_size,
                    kv_len,
                    "default",
                    None,
                    None,
                    None,
                    q,
                    kv_cache,
                    indptr,
                    indices,
                    last_page_len,
                    args,
                    dtype,
                )
            )
        except Exception as exc:
            errors.append(
                {
                    "batch_size": batch_size,
                    "kv_length": kv_len,
                    "run_type": "default",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=4),
                }
            )
            continue

        num_pages = math.ceil(kv_len / PAGE_SIZE)
        for candidate in fixed_candidates(num_pages, args.max_target_split_k):
            try:
                rows.append(
                    run_one(
                        batch_size,
                        kv_len,
                        "fixed",
                        candidate["target_split_k"],
                        candidate["fixed_split_size"],
                        candidate["actual_split_k"],
                        q,
                        kv_cache,
                        indptr,
                        indices,
                        last_page_len,
                        args,
                        dtype,
                    )
                )
            except Exception as exc:
                errors.append(
                    {
                        "batch_size": batch_size,
                        "kv_length": kv_len,
                        "run_type": "fixed",
                        **candidate,
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(limit=4),
                    }
                )

    summary = summarize_rows(rows)
    write_csv(out_dir / "raw_benchmark.csv", rows)
    write_csv(out_dir / "summary.csv", summary)
    plot_batch(summary, batch_size, out_dir / "default_vs_best_fixed_splitk.png")
    (out_dir / "errors.json").write_text(json.dumps(errors, indent=2))
    return summary, errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-sizes", type=parse_int_list, default="1,2,4,8,16")
    parser.add_argument("--kv-start", type=int, default=128)
    parser.add_argument("--kv-end", type=int, default=8192)
    parser.add_argument("--kv-step", type=int, default=128)
    parser.add_argument("--max-target-split-k", type=int, default=10)
    parser.add_argument("--num-qo-heads", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--workspace-mb", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.batch_sizes = [1]
        args.kv_start = 128
        args.kv_end = 512
        args.kv_step = 128
        args.max_target_split_k = 4
        args.warmup = min(args.warmup, 3)
        args.repeat = min(args.repeat, 5)

    if args.num_qo_heads % args.num_kv_heads != 0:
        raise ValueError("--num-qo-heads must be divisible by --num-kv-heads")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    ROOT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    env = collect_env(args)
    (ROOT / "env_info.json").write_text(json.dumps(env, indent=2, default=str))

    start_time = time.time()
    all_summary: List[Dict[str, object]] = []
    all_errors: List[Dict[str, object]] = []
    for batch_size in args.batch_sizes:
        summary, errors = run_batch(args, batch_size, dtype, device)
        all_summary.extend(summary)
        all_errors.extend(errors)

    write_csv(ROOT / "all_summary.csv", all_summary)
    (ROOT / "errors.json").write_text(json.dumps(all_errors, indent=2))
    write_readme(ROOT, all_summary, env, all_errors)
    elapsed = time.time() - start_time
    (ROOT / "run.log").write_text(
        f"completed in {elapsed:.1f}s\n"
        f"batch_sizes={args.batch_sizes}\n"
        f"warmup={args.warmup} repeat={args.repeat}\n"
        f"errors={len(all_errors)}\n"
    )
    print(f"Completed in {elapsed:.1f}s; outputs: {ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
