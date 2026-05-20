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
# NUM_MMA_KV 4 and 8 map to CTA_TILE_KV 256 and 512 for this setup, but they
# exceed the practical dynamic shared-memory launch limit on the local GPU.
SUPPORTED_NUM_MMA_KV = [1, 2]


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


def possible_kv_tile_settings(cta_tile_q: int) -> List[Dict[str, int]]:
    warps_kv = 4 // num_warps_q(cta_tile_q)
    mma_tile_kv = warps_kv * 16
    return [
        {
            "kv_tile_setting_name": "FLASHINFER_FORCE_CTA_TILE_KV",
            "kv_tile_setting_value": mma_tile_kv * num_mma_kv,
            "num_warps_kv": warps_kv,
            "num_mma_kv": num_mma_kv,
        }
        for num_mma_kv in SUPPORTED_NUM_MMA_KV
    ]


def make_inputs(
    kv_len: int,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_pages = math.ceil(kv_len / PAGE_SIZE)
    q = torch.randn(1, num_qo_heads, head_dim, dtype=dtype, device=device)
    kv_cache = torch.randn(num_pages, 2, PAGE_SIZE, num_kv_heads, head_dim, dtype=dtype, device=device)
    indptr = torch.tensor([0, num_pages], dtype=torch.int32, device=device)
    indices = torch.arange(num_pages, dtype=torch.int32, device=device)
    last_page_len = torch.tensor([(kv_len - 1) % PAGE_SIZE + 1], dtype=torch.int32, device=device)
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
    )
    if not wrapper.use_tensor_cores or wrapper._backend != "fa2":
        raise RuntimeError(f"expected Tensor Core FA2 path, got backend={wrapper._backend}")
    return wrapper


def run_one(
    kv_len: int,
    mode: str,
    target_split_k: Optional[int],
    fixed_split_size: Optional[int],
    kv_tile: Optional[Dict[str, int]],
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    indptr: torch.Tensor,
    indices: torch.Tensor,
    last_page_len: torch.Tensor,
    args: argparse.Namespace,
    dtype: torch.dtype,
) -> Dict[str, object]:
    num_pages = math.ceil(kv_len / PAGE_SIZE)
    set_forced_cta_tile_kv(None if kv_tile is None else kv_tile["kv_tile_setting_value"])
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
        kv_chunk_size_tokens = read_kv_chunk_size_tokens(wrapper)
        actual_split_k = actual_split_from_chunk(num_pages, kv_chunk_size_tokens)
        stats = cuda_event_stats_ms(lambda: wrapper.run(q, kv_cache), args.warmup, args.repeat)
    finally:
        clear_kv_tile_env()

    row: Dict[str, object] = {
        "batch_size": 1,
        "kv_length": kv_len,
        "page_size": PAGE_SIZE,
        "num_pages": num_pages,
        "mode": mode,
        "use_tensor_cores": True,
        "target_split_k": "" if target_split_k is None else target_split_k,
        "fixed_split_size": "" if fixed_split_size is None else fixed_split_size,
        "actual_split_k": actual_split_k,
        "kv_tile_setting_name": "default_internal" if kv_tile is None else kv_tile["kv_tile_setting_name"],
        "kv_tile_setting_value": "" if kv_tile is None else kv_tile["kv_tile_setting_value"],
        "latency_ms": stats["latency_ms"],
        "speedup_vs_default": "",
        "notes": "FlashInfer default Tensor Core FA2" if mode == "default" else "",
        "latency_median_ms": stats["latency_median_ms"],
        "latency_min_ms": stats["latency_min_ms"],
        "latency_p95_ms": stats["latency_p95_ms"],
        "latency_max_ms": stats["latency_max_ms"],
        "kv_chunk_size_tokens": kv_chunk_size_tokens,
        "kv_chunk_size_pages": max(1, math.ceil(kv_chunk_size_tokens / PAGE_SIZE))
        if kv_chunk_size_tokens > 0
        else "",
    }
    row.update(plan)
    if kv_tile is not None:
        row["num_warps_kv"] = kv_tile["num_warps_kv"]
        row["num_mma_kv"] = kv_tile["num_mma_kv"]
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
    by_kv: Dict[int, List[Dict[str, object]]] = {}
    for row in rows:
        by_kv.setdefault(int(row["kv_length"]), []).append(row)
    summary: List[Dict[str, object]] = []
    for kv_len, group in sorted(by_kv.items()):
        defaults = [r for r in group if r["mode"] == "default"]
        fixed = [r for r in group if r["mode"] == "fixed"]
        if not defaults or not fixed:
            continue
        default = min(defaults, key=lambda r: float(r["latency_ms"]))
        best = min(fixed, key=lambda r: float(r["latency_ms"]))
        speedup = float(default["latency_ms"]) / float(best["latency_ms"])
        for row in group:
            row["speedup_vs_default"] = (
                float(default["latency_ms"]) / float(row["latency_ms"])
                if row["mode"] == "fixed"
                else 1.0
            )
        summary.append(
            {
                "batch_size": 1,
                "kv_length": kv_len,
                "page_size": PAGE_SIZE,
                "num_pages": int(default["num_pages"]),
                "default_latency_ms": float(default["latency_ms"]),
                "default_actual_split_k": int(default["actual_split_k"]),
                "default_kv_tile_setting": "default_internal",
                "best_latency_ms": float(best["latency_ms"]),
                "best_actual_split_k": int(best["actual_split_k"]),
                "best_fixed_split_size": int(best["fixed_split_size"]),
                "best_target_split_k": int(best["target_split_k"]),
                "best_kv_tile_setting_name": best["kv_tile_setting_name"],
                "best_kv_tile_setting_value": int(best["kv_tile_setting_value"]),
                "speedup": speedup,
            }
        )
    return summary


def plot_outputs(summary: List[Dict[str, object]], raw_rows: List[Dict[str, object]]) -> None:
    plots = ROOT / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(summary).sort_values("kv_length")
    if df.empty:
        return
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    axes[0].plot(df["kv_length"], df["default_actual_split_k"], "k--", linewidth=1.5, label="FlashInfer default actual split-K")
    axes[0].plot(df["kv_length"], df["best_actual_split_k"], color="#2563eb", marker="o", markersize=3, linewidth=1.3, label="Best fixed actual split-K")
    axes[0].set_ylabel("split-K count")
    axes[0].set_title("Default vs best fixed split-K by KV length (batch size = 1)")
    axes[0].legend()

    axes[1].plot(df["kv_length"], df["best_kv_tile_setting_value"], color="#7c3aed", marker="o", markersize=3, linewidth=1.3)
    axes[1].set_ylabel("KV tile")
    axes[1].set_title("Best KV tile setting by KV length (batch size = 1)")

    axes[2].plot(df["kv_length"], df["speedup"], color="#16a34a", marker="o", markersize=3, linewidth=1.3, label="default latency / best latency")
    axes[2].axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    axes[2].set_xlabel("KV length")
    axes[2].set_ylabel("speedup")
    axes[2].set_title("Speedup of best split-K + KV tile over FlashInfer default (batch size = 1)")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(plots / "bs1_splitk_kv_tile_best.png", dpi=180)
    plt.close(fig)

    singles = [
        ("bs1_speedup_by_kv_length.png", "speedup", "Speedup over FlashInfer default", "#16a34a"),
        ("bs1_best_splitk_by_kv_length.png", "best_actual_split_k", "Best actual split-K", "#2563eb"),
        ("bs1_best_kv_tile_by_kv_length.png", "best_kv_tile_setting_value", "Best KV tile setting", "#7c3aed"),
    ]
    for filename, column, ylabel, color in singles:
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(df["kv_length"], df[column], color=color, marker="o", markersize=3, linewidth=1.4)
        if column == "speedup":
            ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_xlabel("KV length")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} by KV length (batch size = 1)")
        fig.tight_layout()
        fig.savefig(plots / filename, dpi=180)
        plt.close(fig)

    raw = pd.DataFrame(raw_rows)
    forced = raw[raw["mode"] == "fixed"].copy()
    for kv_len in [512, 2048, 4096, 8192]:
        sub = forced[forced["kv_length"] == kv_len]
        if sub.empty:
            continue
        pivot = sub.pivot_table(
            index="actual_split_k",
            columns="kv_tile_setting_value",
            values="latency_ms",
            aggfunc="min",
        )
        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(pivot.values, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([str(int(x)) for x in pivot.columns])
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([str(int(x)) for x in pivot.index])
        ax.set_xlabel("KV tile setting")
        ax.set_ylabel("actual split-K")
        ax.set_title(f"Latency heatmap at KV length {kv_len}")
        fig.colorbar(im, ax=ax, label="latency ms")
        fig.tight_layout()
        fig.savefig(plots / f"bs1_heatmap_kv{kv_len}.png", dpi=180)
        plt.close(fig)


def collect_env(args: argparse.Namespace, kv_tiles: List[Dict[str, int]]) -> Dict[str, object]:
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
        "batch_size": 1,
        "kv_lengths": f"{args.kv_start}..{args.kv_end} step {args.kv_step}",
        "target_split_k": f"1..{args.max_target_split_k}",
        "num_qo_heads": args.num_qo_heads,
        "num_kv_heads": args.num_kv_heads,
        "head_dim": args.head_dim,
        "dtype": args.dtype,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "kv_tile_candidates": [r["kv_tile_setting_value"] for r in kv_tiles],
    }


def write_readme(summary: List[Dict[str, object]], env: Dict[str, object], errors: List[Dict[str, object]]) -> None:
    lines = [
        "# Tensor Core Split-K + KV Tile Experiment",
        "",
        "## Purpose",
        "Tensor Core paged decode attention에서 split-K와 KV tile setting을 함께 조정했을 때 FlashInfer default 대비 성능 개선 가능성을 확인한다.",
        "",
        "## Fixed Conditions",
        "- batch size = 1",
        "- page size = 16",
        "- model = Llama3 8B (`num_qo_heads=32`, `num_kv_heads=8`, `head_dim=128`)",
        "- KV length = 128~8192 stride 128",
        "- `use_tensor_cores=True`, `backend='fa2'`",
        "",
        "## Split-K Control",
        "`fixed_split_size`를 page 단위로 전달해서 actual split-K를 간접 제어했다. 기록한 값은 `actual_split_k = ceil(num_pages / fixed_split_size)`이며, 실행 후 workspace의 `kv_chunk_size_ptr`에서 읽은 chunk 크기로 다시 계산했다.",
        "",
        "## KV Tile Candidates",
        "- Tensor Core decode wrapper는 `/root/flashinfer/flashinfer/decode.py`에서 FA2 prefill module을 호출한다.",
        "- KV tile은 `/root/flashinfer/include/flashinfer/attention/prefill.cuh`의 `CTA_TILE_KV = NUM_MMA_KV * NUM_WARPS_KV * 16`이 실질적인 KV 방향 tile이다.",
        "- 로컬 FlashInfer 패치가 `FLASHINFER_FORCE_CTA_TILE_KV`를 읽어 `NUM_MMA_KV` dispatch를 강제한다.",
        "- batch decode q 길이 1, Llama3 8B GQA group 4에서는 plan의 `cta_tile_q=16`, `NUM_WARPS_KV=4`가 된다.",
        "- template dispatch상 `NUM_MMA_KV` 1/2/4/8은 `CTA_TILE_KV` `[64, 128, 256, 512]`에 해당하지만, 256/512는 현재 GPU에서 dynamic shared memory launch가 `invalid argument`로 실패해 실제 sweep 후보는 `[64, 128]`로 제한했다.",
        "- FlashInfer default 내부 KV tile은 별도 API/plan_info에 노출되지 않아 `default_internal`로 기록했다.",
        "",
        "## Environment",
    ]
    for key, value in env.items():
        lines.append(f"- {key}: {value}")
    if summary:
        speeds = [float(r["speedup"]) for r in summary]
        best = max(summary, key=lambda r: float(r["speedup"]))
        over_one = [r for r in summary if float(r["speedup"]) > 1.0]
        best_splits = [int(r["best_actual_split_k"]) for r in summary]
        best_tiles = [int(r["best_kv_tile_setting_value"]) for r in summary]
        lines += [
            "",
            "## Result Summary",
            f"- mean speedup: {statistics.fmean(speeds):.4f}x",
            f"- max speedup: {float(best['speedup']):.4f}x at KV={best['kv_length']} with actual split-K={best['best_actual_split_k']}, fixed_split_size={best['best_fixed_split_size']}, KV tile={best['best_kv_tile_setting_value']}",
            f"- speedup > 1.0 points: {len(over_one)} / {len(summary)}",
            f"- best actual split-K range: {min(best_splits)}..{max(best_splits)}",
            f"- best KV tile values used: {sorted(set(best_tiles))}",
        ]
    lines += [
        "",
        "## Outputs",
        "- `raw_results.csv`",
        "- `summary_best_by_kv_length.csv`",
        "- `plots/bs1_splitk_kv_tile_best.png`",
        "- `plots/bs1_best_splitk_by_kv_length.png`",
        "- `plots/bs1_best_kv_tile_by_kv_length.png`",
        "- `plots/bs1_speedup_by_kv_length.png`",
        "- optional heatmaps: `plots/bs1_heatmap_kv*.png`",
        "",
        "## Notes",
        "- CUDA Core decode의 `FLASHINFER_FORCE_DECODE_KV_TILE`가 아니라 Tensor Core FA2 경로의 `FLASHINFER_FORCE_CTA_TILE_KV`를 사용했다.",
        "- KV tile override는 Python 변수만 추가한 것이 아니라 C++ dispatch 전에 env var를 읽어 kernel template parameter `NUM_MMA_KV`를 바꾸는 경로다.",
    ]
    if errors:
        lines.append(f"- errors/skips: {len(errors)} entries in `errors.json`.")
    else:
        lines.append("- errors/skips: none.")
    ROOT.joinpath("README.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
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

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    rows: List[Dict[str, object]] = []
    errors: List[Dict[str, object]] = []
    clear_kv_tile_env()

    # A small plan discovers cta_tile_q, which determines legal CTA_TILE_KV values.
    q0, kv0, indptr0, indices0, last0 = make_inputs(
        args.kv_start, args.num_qo_heads, args.num_kv_heads, args.head_dim, dtype, device
    )
    probe = make_wrapper(
        args.workspace_mb, indptr0, indices0, last0, args.num_qo_heads, args.num_kv_heads,
        args.head_dim, dtype, None
    )
    probe_plan = plan_info_dict(probe._plan_info)
    cta_tile_q = int(probe_plan["cta_tile_q"])
    kv_tiles = possible_kv_tile_settings(cta_tile_q)
    del q0, kv0, indptr0, indices0, last0, probe
    torch.cuda.empty_cache()

    env = collect_env(args, kv_tiles)
    env["discovered_cta_tile_q"] = cta_tile_q
    (ROOT / "env_info.json").write_text(json.dumps(env, indent=2, default=str))

    start_time = time.time()
    kv_lengths = list(range(args.kv_start, args.kv_end + 1, args.kv_step))
    for idx, kv_len in enumerate(kv_lengths, 1):
        print(f"[bs1] {idx}/{len(kv_lengths)} KV={kv_len}", flush=True)
        q, kv_cache, indptr, indices, last_page_len = make_inputs(
            kv_len, args.num_qo_heads, args.num_kv_heads, args.head_dim, dtype, device
        )
        try:
            rows.append(
                run_one(kv_len, "default", None, None, None, q, kv_cache, indptr, indices, last_page_len, args, dtype)
            )
        except Exception as exc:
            errors.append({"kv_length": kv_len, "mode": "default", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=5)})
            continue

        num_pages = math.ceil(kv_len / PAGE_SIZE)
        seen = set()
        for split in fixed_candidates(num_pages, args.max_target_split_k):
            for kv_tile in kv_tiles:
                key = (split["actual_split_k"], split["fixed_split_size"], kv_tile["kv_tile_setting_value"])
                if key in seen:
                    continue
                seen.add(key)
                try:
                    rows.append(
                        run_one(
                            kv_len,
                            "fixed",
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
                    errors.append({"kv_length": kv_len, "mode": "fixed", **split, **kv_tile, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=5)})

        write_csv(ROOT / "raw_results.csv", rows)
        write_csv(ROOT / "summary_best_by_kv_length.csv", summarize(rows))
        (ROOT / "errors.json").write_text(json.dumps(errors, indent=2))
        del q, kv_cache, indptr, indices, last_page_len
        torch.cuda.empty_cache()

    summary = summarize(rows)
    write_csv(ROOT / "raw_results.csv", rows)
    write_csv(ROOT / "summary_best_by_kv_length.csv", summary)
    plot_outputs(summary, rows)
    (ROOT / "errors.json").write_text(json.dumps(errors, indent=2))
    write_readme(summary, env, errors)
    elapsed = time.time() - start_time
    (ROOT / "run.log").write_text(f"completed in {elapsed:.1f}s\nwarmup={args.warmup} repeat={args.repeat}\nerrors={len(errors)}\n")
    print(f"Completed in {elapsed:.1f}s; outputs: {ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
