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


ROOT = Path(__file__).resolve().parent
FLASHINFER_SOURCE = Path(os.environ.get("FLASHINFER_SOURCE_DIR", "/root/flashinfer"))
if (FLASHINFER_SOURCE / "flashinfer" / "__init__.py").exists():
    sys.path.insert(0, str(FLASHINFER_SOURCE))
os.environ["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"

import matplotlib.pyplot as plt
import pandas as pd
import torch

import flashinfer
from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper


PAGE_SIZE = 16
KV_TILE_CANDIDATES = [64, 128]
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


def clear_kv_tile_env() -> None:
    for name in (
        "FLASHINFER_FORCE_CTA_TILE_KV",
        "FLASHINFER_FORCE_NUM_MMA_KV",
        "FLASHINFER_FORCE_DECODE_KV_TILE",
        "FLASHINFER_FORCE_DECODE_TILE_SIZE_PER_BDX",
    ):
        os.environ.pop(name, None)


def set_forced_cta_tile_kv(value: Optional[int]) -> None:
    clear_kv_tile_env()
    if value is not None:
        os.environ["FLASHINFER_FORCE_CTA_TILE_KV"] = str(value)


def percentile(sorted_values: List[float], q: float) -> float:
    idx = min(len(sorted_values) - 1, max(0, math.ceil(len(sorted_values) * q) - 1))
    return sorted_values[idx]


def cuda_event_stats_ms(fn, warmup: int, repeat: int, trim_fraction: float) -> Dict[str, float]:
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
    mean = float(statistics.fmean(times))
    trim_n = int(len(sorted_times) * trim_fraction)
    if trim_n > 0 and 2 * trim_n < len(sorted_times):
        trimmed = sorted_times[trim_n:-trim_n]
    else:
        trimmed = sorted_times
    trimmed_mean = float(statistics.fmean(trimmed))
    return {
        "latency_ms": mean,
        "latency_mean_ms": mean,
        "latency_adjusted_ms": trimmed_mean,
        "latency_median_ms": float(statistics.median(times)),
        "latency_min_ms": float(min(times)),
        "latency_p95_ms": float(percentile(sorted_times, 0.95)),
        "latency_max_ms": float(max(times)),
        "latency_trim_fraction": float(trim_fraction),
        "latency_trimmed_count": int(len(trimmed)),
        "latency_sample_count": int(len(times)),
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


def actual_split_from_chunk(num_pages: int, kv_chunk_size_tokens: int) -> int:
    if kv_chunk_size_tokens <= 0:
        return 1
    chunk_pages = max(1, math.ceil(kv_chunk_size_tokens / PAGE_SIZE))
    return max(1, math.ceil(num_pages / chunk_pages))


def fixed_candidates(num_pages: int, max_target_split_k: int) -> List[Dict[str, int]]:
    by_key: Dict[Tuple[int, int], Dict[str, int]] = {}
    for target in range(1, max_target_split_k + 1):
        fixed_split_size = max(1, math.ceil(num_pages / target))
        actual = max(1, math.ceil(num_pages / fixed_split_size))
        key = (fixed_split_size, actual)
        if key not in by_key:
            by_key[key] = {
                "target_split_k": target,
                "fixed_split_size": fixed_split_size,
                "actual_split_k": actual,
            }
    return sorted(by_key.values(), key=lambda r: (r["actual_split_k"], r["fixed_split_size"]))


def num_warps_q(cta_tile_q: int) -> int:
    if cta_tile_q % 64 == 0:
        return 4
    if cta_tile_q % 32 == 0:
        return 2
    return 1


def default_cta_tile_kv(cta_tile_q: int, head_dim: int, dtype: torch.dtype) -> int:
    dtype_bytes = torch.empty((), dtype=dtype).element_size()
    warps_q = num_warps_q(cta_tile_q)
    warps_kv = 4 // warps_q
    num_mma_q = cta_tile_q // (warps_q * 16)
    max_num_mma_kv_reg = 8 // num_mma_q
    props = torch.cuda.get_device_properties(0)
    max_smem_per_sm = getattr(props, "shared_memory_per_multiprocessor", 102400)
    base_smem = cta_tile_q * head_dim * dtype_bytes + (head_dim + head_dim) * 16 * warps_kv * dtype_bytes
    num_ctas_per_sm = 2 if max_smem_per_sm >= 2 * base_smem else 1
    max_smem_per_threadblock = max_smem_per_sm // num_ctas_per_sm
    denom = (head_dim + head_dim) * 16 * warps_kv * dtype_bytes
    max_num_mma_kv_smem = max(0, (max_smem_per_threadblock - cta_tile_q * head_dim * dtype_bytes) // denom)
    max_mma = min(max_num_mma_kv_smem, max_num_mma_kv_reg)
    if max_mma >= 8:
        num_mma_kv = 8
    elif max_mma >= 4:
        num_mma_kv = 4
    elif max_mma >= 2:
        num_mma_kv = 2
    elif max_mma >= 1:
        num_mma_kv = 1
    else:
        raise RuntimeError(f"Could not infer default NUM_MMA_KV from cta_tile_q={cta_tile_q}")
    return int(num_mma_kv * warps_kv * 16)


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
    kv_cache = torch.randn(total_pages, 2, PAGE_SIZE, num_kv_heads, head_dim, dtype=dtype, device=device)
    indptr = torch.tensor([i * num_pages for i in range(batch_size + 1)], dtype=torch.int32, device=device)
    indices = torch.arange(total_pages, dtype=torch.int32, device=device)
    last_page_len = torch.full((batch_size,), (kv_len - 1) % PAGE_SIZE + 1, dtype=torch.int32, device=device)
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
) -> BatchDecodeWithPagedKVCacheWrapper:
    workspace = torch.empty(workspace_mb * 1024 * 1024, dtype=torch.uint8, device=indptr.device)
    wrapper = BatchDecodeWithPagedKVCacheWrapper(workspace, "NHD", use_tensor_cores=True, backend="fa2")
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
    )
    if not wrapper.use_tensor_cores or wrapper._backend != "fa2":
        raise RuntimeError(f"expected Tensor Core FA2 path, got backend={wrapper._backend}")
    return wrapper


def run_one(
    batch_size: int,
    kv_len: int,
    mode: str,
    target_split_k: Optional[int],
    fixed_split_size: Optional[int],
    kv_tile: Optional[int],
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    indptr: torch.Tensor,
    indices: torch.Tensor,
    last_page_len: torch.Tensor,
    args: argparse.Namespace,
    dtype: torch.dtype,
) -> Dict[str, object]:
    num_pages = math.ceil(kv_len / PAGE_SIZE)
    set_forced_cta_tile_kv(kv_tile)
    try:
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
        inferred_default_kv_tile = default_cta_tile_kv(int(plan["cta_tile_q"]), args.head_dim, dtype)
        kv_chunk_size_tokens = read_kv_chunk_size_tokens(wrapper)
        actual_split_k = actual_split_from_chunk(num_pages, kv_chunk_size_tokens)
        stats = cuda_event_stats_ms(
            lambda: wrapper.run(q, kv_cache), args.warmup, args.repeat, args.trim_fraction
        )
    finally:
        clear_kv_tile_env()

    effective_kv_tile = inferred_default_kv_tile if mode == "default" else int(kv_tile)
    notes = (
        "FlashInfer default; KV tile inferred from FA2 Tensor Core prefill.cuh heuristic"
        if mode == "default"
        else "custom fixed_split_size plus forced FLASHINFER_FORCE_CTA_TILE_KV"
    )
    row: Dict[str, object] = {
        "batch_size": batch_size,
        "kv_length": kv_len,
        "page_size": PAGE_SIZE,
        "num_pages": num_pages,
        "mode": mode,
        "use_tensor_cores": True,
        "target_split_k": "" if target_split_k is None else target_split_k,
        "fixed_split_size": "" if fixed_split_size is None else fixed_split_size,
        "actual_split_k": actual_split_k,
        "kv_tile": effective_kv_tile,
        "latency_ms": stats["latency_ms"],
        "latency_mean_ms": stats["latency_mean_ms"],
        "latency_adjusted_ms": stats["latency_adjusted_ms"],
        "latency_median_ms": stats["latency_median_ms"],
        "latency_min_ms": stats["latency_min_ms"],
        "notes": notes,
        "latency_p95_ms": stats["latency_p95_ms"],
        "latency_max_ms": stats["latency_max_ms"],
        "latency_trim_fraction": stats["latency_trim_fraction"],
        "latency_trimmed_count": stats["latency_trimmed_count"],
        "latency_sample_count": stats["latency_sample_count"],
        "kv_chunk_size_tokens": kv_chunk_size_tokens,
        "kv_chunk_size_pages": max(1, math.ceil(kv_chunk_size_tokens / PAGE_SIZE)) if kv_chunk_size_tokens > 0 else "",
    }
    row.update(plan)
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


def summarize(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    by_key: Dict[Tuple[int, int], List[Dict[str, object]]] = {}
    for row in rows:
        by_key.setdefault((int(row["batch_size"]), int(row["kv_length"])), []).append(row)
    summary: List[Dict[str, object]] = []
    for (batch_size, kv_len), group in sorted(by_key.items()):
        defaults = [r for r in group if r["mode"] == "default"]
        if not defaults:
            continue
        default = min(defaults, key=lambda r: float(r["latency_adjusted_ms"]))
        best = min(group, key=lambda r: float(r["latency_adjusted_ms"]))
        default_latency = float(default["latency_adjusted_ms"])
        best_latency = float(best["latency_adjusted_ms"])
        summary.append(
            {
                "batch_size": batch_size,
                "kv_length": kv_len,
                "page_size": PAGE_SIZE,
                "num_pages": int(default["num_pages"]),
                "default_latency_ms": float(default["latency_ms"]),
                "default_latency_adjusted_ms": default_latency,
                "default_latency_median_ms": float(default["latency_median_ms"]),
                "default_actual_split_k": int(default["actual_split_k"]),
                "default_kv_tile": int(default["kv_tile"]),
                "best_mode": best["mode"],
                "best_latency_ms": float(best["latency_ms"]),
                "best_latency_adjusted_ms": best_latency,
                "best_latency_median_ms": float(best["latency_median_ms"]),
                "best_actual_split_k": int(best["actual_split_k"]),
                "best_kv_tile": int(best["kv_tile"]),
                "best_target_split_k": "" if best["mode"] == "default" else int(best["target_split_k"]),
                "best_fixed_split_size": "" if best["mode"] == "default" else int(best["fixed_split_size"]),
                "speedup": default_latency / best_latency if best_latency > 0 else float("nan"),
                "speedup_mean_latency": float(default["latency_ms"]) / float(best["latency_ms"])
                if float(best["latency_ms"]) > 0
                else float("nan"),
            }
        )
    return summary


def plot_batch(summary: List[Dict[str, object]], batch_size: int) -> None:
    plots = ROOT / "plots"
    df = pd.DataFrame(summary)
    df = df[df["batch_size"] == batch_size].sort_values("kv_length")
    if df.empty:
        return
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(
        f"Tensor Core paged decode outlier-adjusted, page size 16, batch size {batch_size}",
        fontsize=14,
    )

    axes[0].plot(df["kv_length"], df["default_actual_split_k"], color="black", linewidth=1.6, label="FlashInfer default actual split-K")
    axes[0].plot(df["kv_length"], df["best_actual_split_k"], color="#2563eb", marker="o", markersize=3, linewidth=1.3, label="Overall best actual split-K")
    axes[0].set_ylabel("split-K count")
    axes[0].set_title("Default vs overall best split-K by KV length")
    axes[0].legend()

    axes[1].plot(df["kv_length"], df["default_kv_tile"], color="black", linewidth=1.6, label="FlashInfer default KV tile")
    axes[1].plot(df["kv_length"], df["best_kv_tile"], color="#7c3aed", marker="o", markersize=3, linewidth=1.3, label="Overall best KV tile")
    axes[1].set_ylabel("KV tile")
    axes[1].set_title("Default vs overall best KV tile by KV length")
    axes[1].legend()

    axes[2].plot(df["kv_length"], df["speedup"], color="#16a34a", marker="o", markersize=3, linewidth=1.3, label="default latency / overall best latency")
    axes[2].axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    axes[2].set_xlabel("KV length")
    axes[2].set_ylabel("speedup")
    axes[2].set_title("Adjusted speedup of overall best over FlashInfer default")
    axes[2].legend()

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(plots / f"bs{batch_size}_splitk_kv_tile_overall_best.png", dpi=180)
    plt.close(fig)


def plot_all(summary: List[Dict[str, object]], batch_sizes: List[int]) -> None:
    plots = ROOT / "plots"
    df = pd.DataFrame(summary).sort_values(["batch_size", "kv_length"])
    if df.empty:
        return
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(len(batch_sizes), 3, figsize=(18, 3.0 * len(batch_sizes)), sharex=True)
    fig.suptitle("Tensor Core paged decode outlier-adjusted overall best, page size 16", fontsize=16)

    for row_idx, bs in enumerate(batch_sizes):
        sub = df[df["batch_size"] == bs]
        if sub.empty:
            continue
        ax = axes[row_idx, 0]
        ax.plot(sub["kv_length"], sub["default_actual_split_k"], color="black", linewidth=1.4)
        ax.plot(sub["kv_length"], sub["best_actual_split_k"], color="#2563eb", marker="o", markersize=2.4, linewidth=1.1)
        ax.set_title(f"bs{bs} split-K")
        ax.set_ylabel("count")

        ax = axes[row_idx, 1]
        ax.plot(sub["kv_length"], sub["default_kv_tile"], color="black", linewidth=1.4)
        ax.plot(sub["kv_length"], sub["best_kv_tile"], color="#7c3aed", marker="o", markersize=2.4, linewidth=1.1)
        ax.set_title(f"bs{bs} KV tile")
        ax.set_ylabel("tile")

        ax = axes[row_idx, 2]
        ax.plot(sub["kv_length"], sub["speedup"], color="#16a34a", marker="o", markersize=2.4, linewidth=1.1)
        ax.axhline(1.0, color="black", linestyle="--", linewidth=0.9)
        ax.set_title(f"bs{bs} speedup")
        ax.set_ylabel("x")

    axes[0, 0].legend(["FlashInfer default actual split-K", "Overall best actual split-K"], fontsize=8)
    axes[0, 1].legend(["FlashInfer default KV tile", "Overall best KV tile"], fontsize=8)
    axes[0, 2].legend(["default latency / overall best latency"], fontsize=8)
    for ax in axes[-1, :]:
        ax.set_xlabel("KV length")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(plots / "all_batch_splitk_kv_tile_overall_best.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    for bs in batch_sizes:
        sub = df[df["batch_size"] == bs]
        if not sub.empty:
            ax.plot(sub["kv_length"], sub["speedup"], marker="o", markersize=2.5, linewidth=1.2, label=f"bs{bs}")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_title("Tensor Core paged decode adjusted speedup by batch size, page size 16")
    ax.set_xlabel("KV length")
    ax.set_ylabel("default latency / overall best latency")
    ax.legend(ncol=5)
    fig.tight_layout()
    fig.savefig(plots / "all_batch_speedup_overall_best.png", dpi=180)
    plt.close(fig)


def collect_env(args: argparse.Namespace) -> Dict[str, object]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=FLASHINFER_SOURCE, text=True).strip()
    except Exception:
        commit = None
    return {
        "python": sys.executable,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "flashinfer_source": str(FLASHINFER_SOURCE),
        "flashinfer_file": getattr(flashinfer, "__file__", None),
        "flashinfer_version": getattr(flashinfer, "__version__", None),
        "flashinfer_git_commit": commit,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_capability": torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None,
        "page_size": PAGE_SIZE,
        "batch_sizes": args.batch_sizes,
        "kv_lengths": f"{args.kv_start}..{args.kv_end} step {args.kv_step}",
        "target_split_k": f"1..{args.max_target_split_k}",
        "kv_tile_candidates": KV_TILE_CANDIDATES,
        "num_qo_heads": args.num_qo_heads,
        "num_kv_heads": args.num_kv_heads,
        "head_dim": args.head_dim,
        "dtype": args.dtype,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "trim_fraction": args.trim_fraction,
        "adjusted_latency": "10% two-sided trimmed mean of CUDA event samples",
    }


def write_readme(summary: List[Dict[str, object]], env: Dict[str, object], errors: List[Dict[str, object]]) -> None:
    lines = [
        "# Tensor Core Split-K + KV Tile Outlier-Adjusted Experiment",
        "",
        "## Purpose",
        "Tensor Core paged decode attention에서 split-K와 KV tile을 함께 조정했을 때 FlashInfer default 대비 개선 가능성을 확인한다.",
        "",
        "## Conditions",
        "- `use_tensor_cores=True`, `backend='fa2'`",
        "- page size = 16",
        "- batch size = 1, 2, 4, 8, 16",
        "- model = Llama3 8B (`num_qo_heads=32`, `num_kv_heads=8`, `head_dim=128`)",
        "- KV length = 128~8192 stride 128",
        "- split-K target candidates = 1~10, converted to `fixed_split_size = ceil(num_pages / target_split_k)`",
        "- KV tile candidates = 64, 128. Template candidates 256 and 512 were excluded because they fail dynamic shared-memory launch on RTX 3090.",
        "",
        "## Best Selection",
        "Best is selected from FlashInfer default plus all custom candidates using `latency_adjusted_ms`, a two-sided trimmed mean of CUDA event samples. If default is fastest, `best_mode=default`, `speedup=1.0`, and the best split-K/KV tile lines overlap the default lines.",
        "",
        "## Outlier Adjustment",
        "- Each candidate is warmed up before timing.",
        "- Each candidate records 100 CUDA-event latency samples by default.",
        "- The adjusted latency drops the lowest 10% and highest 10% of samples, then averages the remaining 80 samples.",
        "- Raw mean, median, min, p95, and max are still saved in `raw_results.csv`.",
        "- `summary_best_by_batch_kv.csv` uses `default_latency_adjusted_ms / best_latency_adjusted_ms` as `speedup`.",
        "",
        "## Default KV Tile",
        "FlashInfer does not expose Tensor Core FA2 default `CTA_TILE_KV` in `plan_info`. The script infers it by reproducing `/root/flashinfer/include/flashinfer/attention/prefill.cuh` dispatch: `CTA_TILE_KV = NUM_MMA_KV * NUM_WARPS_KV * 16`, with `NUM_MMA_KV` chosen from register and dynamic shared-memory limits. For this Llama3 8B setup on RTX 3090 the inferred default KV tile is 64.",
        "",
        "## Environment",
    ]
    for key, value in env.items():
        lines.append(f"- {key}: {value}")

    if summary:
        df = pd.DataFrame(summary)
        lines += ["", "## Result Summary"]
        for bs in sorted(df["batch_size"].unique()):
            sub = df[df["batch_size"] == bs]
            best = sub.loc[sub["speedup"].idxmax()]
            default_count = int((sub["best_mode"] == "default").sum())
            custom_count = int((sub["best_mode"] == "custom").sum())
            lines.append(
                f"- bs{bs}: mean speedup={sub['speedup'].mean():.4f}x, "
                f"max={best['speedup']:.4f}x at KV={int(best['kv_length'])}, "
                f"best_mode counts default/custom={default_count}/{custom_count}, "
                f"best split-K range={int(sub['best_actual_split_k'].min())}..{int(sub['best_actual_split_k'].max())}, "
                f"best KV tiles={sorted(int(x) for x in sub['best_kv_tile'].unique())}."
            )
    lines += [
        "",
        "## Outputs",
        "- `raw_results.csv`",
        "- `summary_best_by_batch_kv.csv`",
        "- `plots/bs{1,2,4,8,16}_splitk_kv_tile_overall_best.png`",
        "- `plots/all_batch_splitk_kv_tile_overall_best.png`",
        "- `plots/all_batch_speedup_overall_best.png`",
    ]
    lines.append(f"- errors/skips: {len(errors)} entries in `errors.json`.")
    ROOT.joinpath("README.md").write_text("\n".join(lines) + "\n")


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
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--trim-fraction", type=float, default=0.10)
    parser.add_argument("--workspace-mb", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.batch_sizes = [1, 2]
        args.kv_start = 128
        args.kv_end = 512
        args.kv_step = 128
        args.max_target_split_k = 4
        args.warmup = min(args.warmup, 3)
        args.repeat = min(args.repeat, 5)

    if args.num_qo_heads % args.num_kv_heads != 0:
        raise ValueError("--num-qo-heads must be divisible by --num-kv-heads")
    if not (0.0 <= args.trim_fraction < 0.5):
        raise ValueError("--trim-fraction must be in [0, 0.5)")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    rows: List[Dict[str, object]] = []
    errors: List[Dict[str, object]] = []
    clear_kv_tile_env()
    env = collect_env(args)
    (ROOT / "env_info.json").write_text(json.dumps(env, indent=2, default=str))

    start_time = time.time()
    kv_lengths = list(range(args.kv_start, args.kv_end + 1, args.kv_step))
    for batch_size in args.batch_sizes:
        for idx, kv_len in enumerate(kv_lengths, 1):
            print(f"[bs{batch_size}] {idx}/{len(kv_lengths)} KV={kv_len}", flush=True)
            q, kv_cache, indptr, indices, last_page_len = make_inputs(
                batch_size, kv_len, args.num_qo_heads, args.num_kv_heads, args.head_dim, dtype, device
            )
            try:
                rows.append(
                    run_one(batch_size, kv_len, "default", None, None, None, q, kv_cache, indptr, indices, last_page_len, args, dtype)
                )
            except Exception as exc:
                errors.append({"batch_size": batch_size, "kv_length": kv_len, "mode": "default", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=5)})
                continue

            num_pages = math.ceil(kv_len / PAGE_SIZE)
            seen = set()
            for split in fixed_candidates(num_pages, args.max_target_split_k):
                for kv_tile in KV_TILE_CANDIDATES:
                    key = (split["actual_split_k"], split["fixed_split_size"], kv_tile)
                    if key in seen:
                        continue
                    seen.add(key)
                    try:
                        rows.append(
                            run_one(
                                batch_size,
                                kv_len,
                                "custom",
                                split["target_split_k"],
                                split["fixed_split_size"],
                                kv_tile,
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
                        errors.append({"batch_size": batch_size, "kv_length": kv_len, "mode": "custom", **split, "kv_tile": kv_tile, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=5)})

            summary = summarize(rows)
            write_csv(ROOT / "raw_results.csv", rows)
            write_csv(ROOT / "summary_best_by_batch_kv.csv", summary)
            (ROOT / "errors.json").write_text(json.dumps(errors, indent=2))
            del q, kv_cache, indptr, indices, last_page_len
            torch.cuda.empty_cache()

    summary = summarize(rows)
    write_csv(ROOT / "raw_results.csv", rows)
    write_csv(ROOT / "summary_best_by_batch_kv.csv", summary)
    for batch_size in args.batch_sizes:
        plot_batch(summary, batch_size)
    plot_all(summary, args.batch_sizes)
    (ROOT / "errors.json").write_text(json.dumps(errors, indent=2))
    write_readme(summary, env, errors)
    elapsed = time.time() - start_time
    (ROOT / "run.log").write_text(
        f"completed in {elapsed:.1f}s\nbatch_sizes={args.batch_sizes}\nwarmup={args.warmup} repeat={args.repeat}\nerrors={len(errors)}\n"
    )
    print(f"Completed in {elapsed:.1f}s; outputs: {ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
