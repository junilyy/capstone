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
KV_TILE_CANDIDATES = list(range(8, 129, 8))
PLAN_INFO_NAMES = [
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


def clear_kv_tile_env() -> None:
    for name in ("FLASHINFER_FORCE_CTA_TILE_KV", "FLASHINFER_FORCE_NUM_MMA_KV"):
        os.environ.pop(name, None)


def set_forced_cta_tile_kv(value: Optional[int]) -> None:
    clear_kv_tile_env()
    if value is not None:
        os.environ["FLASHINFER_FORCE_CTA_TILE_KV"] = str(value)


def write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plan_info_dict(plan_info: Optional[Iterable[int]]) -> Dict[str, Optional[int]]:
    if plan_info is None:
        return {}
    values = [int(x) for x in plan_info]
    return {
        name: values[i] if i < len(values) else None
        for i, name in enumerate(PLAN_INFO_NAMES)
    }


def num_warps_q(cta_tile_q: int) -> int:
    if cta_tile_q % 64 == 0:
        return 4
    if cta_tile_q % 32 == 0:
        return 2
    return 1


def num_warps_kv(cta_tile_q: int) -> int:
    return 4 // num_warps_q(cta_tile_q)


def mma_tile_kv(cta_tile_q: int) -> int:
    return num_warps_kv(cta_tile_q) * 16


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
    )
    if not wrapper.use_tensor_cores or wrapper._backend != "fa2":
        raise RuntimeError(f"expected Tensor Core FA2 path, got backend={wrapper._backend}")
    return wrapper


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
    return {
        "latency_ms": float(statistics.fmean(times)),
        "latency_mean_ms": float(statistics.fmean(times)),
        "latency_median_ms": float(statistics.median(times)),
        "latency_min_ms": float(min(times)),
    }


def run_output(wrapper: BatchDecodeWithPagedKVCacheWrapper, q: torch.Tensor, kv_cache: torch.Tensor) -> torch.Tensor:
    out = wrapper.run(q, kv_cache)
    torch.cuda.synchronize()
    return out


def discover_default_plan(args: argparse.Namespace, dtype: torch.dtype, device: torch.device) -> Dict[str, int]:
    q, kv_cache, indptr, indices, last = make_inputs(
        args.feasibility_kv_len, args.num_qo_heads, args.num_kv_heads, args.head_dim, dtype, device
    )
    clear_kv_tile_env()
    wrapper = make_wrapper(args.workspace_mb, indptr, indices, last, args.num_qo_heads, args.num_kv_heads, args.head_dim, dtype)
    info = plan_info_dict(wrapper._plan_info)
    out = run_output(wrapper, q, kv_cache)
    if not torch.isfinite(out).all():
        raise RuntimeError("default Tensor Core output contains non-finite values")
    return {"cta_tile_q": int(info["cta_tile_q"]), "mma_tile_kv": mma_tile_kv(int(info["cta_tile_q"]))}


def classify_candidate_precheck(kv_tile: int, discovered: Dict[str, int]) -> Tuple[bool, str]:
    unit = discovered["mma_tile_kv"]
    if kv_tile % unit != 0:
        return False, (
            f"requested CTA_TILE_KV={kv_tile} is not representable for discovered cta_tile_q="
            f"{discovered['cta_tile_q']}; Tensor Core kernel requires a multiple of "
            f"NUM_WARPS_KV*16={unit}"
        )
    num_mma = kv_tile // unit
    if num_mma < 1 or num_mma > 8:
        return False, f"requested CTA_TILE_KV={kv_tile} maps to NUM_MMA_KV={num_mma}, outside dispatch range 1..8"
    return True, f"maps to NUM_MMA_KV={num_mma}, NUM_WARPS_KV={num_warps_kv(discovered['cta_tile_q'])}"


def check_candidate(
    kv_tile: int,
    args: argparse.Namespace,
    dtype: torch.dtype,
    device: torch.device,
    default_out: torch.Tensor,
    tensors: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    discovered: Dict[str, int],
) -> Dict[str, object]:
    row = {
        "kv_tile": kv_tile,
        "compile_status": "not_run",
        "launch_status": "not_run",
        "correctness_status": "not_run",
        "final_status": "not_run",
        "failure_reason": "",
        "notes": "",
    }
    representable, note = classify_candidate_precheck(kv_tile, discovered)
    row["notes"] = note
    if not representable:
        row["compile_status"] = "compile_failed"
        row["final_status"] = "compile_failed"
        row["failure_reason"] = note
        return row

    q, kv_cache, indptr, indices, last_page_len = tensors
    set_forced_cta_tile_kv(kv_tile)
    try:
        wrapper = make_wrapper(
            args.workspace_mb, indptr, indices, last_page_len,
            args.num_qo_heads, args.num_kv_heads, args.head_dim, dtype
        )
        row["compile_status"] = "success"
    except Exception as exc:
        row["compile_status"] = "compile_failed"
        row["final_status"] = "compile_failed"
        row["failure_reason"] = f"{type(exc).__name__}: {exc}"
        return row

    try:
        out = run_output(wrapper, q, kv_cache)
        row["launch_status"] = "success"
    except Exception as exc:
        row["launch_status"] = "launch_failed"
        row["final_status"] = "launch_failed"
        row["failure_reason"] = f"{type(exc).__name__}: {exc}"
        return row
    finally:
        clear_kv_tile_env()

    try:
        max_abs = float((out.float() - default_out.float()).abs().max().item())
        ok = bool(torch.allclose(out.float(), default_out.float(), rtol=args.rtol, atol=args.atol))
        row["notes"] = f"{row['notes']}; max_abs_diff_vs_default={max_abs:.6g}"
        if ok:
            row["correctness_status"] = "success"
            row["final_status"] = "success"
        else:
            row["correctness_status"] = "correctness_failed"
            row["final_status"] = "correctness_failed"
            row["failure_reason"] = f"allclose failed with rtol={args.rtol}, atol={args.atol}, max_abs_diff={max_abs:.6g}"
    except Exception as exc:
        row["correctness_status"] = "correctness_failed"
        row["final_status"] = "correctness_failed"
        row["failure_reason"] = f"{type(exc).__name__}: {exc}"
    return row


def feasibility_scan(args: argparse.Namespace, dtype: torch.dtype, device: torch.device, discovered: Dict[str, int]) -> List[Dict[str, object]]:
    tensors = make_inputs(
        args.feasibility_kv_len, args.num_qo_heads, args.num_kv_heads, args.head_dim, dtype, device
    )
    q, kv_cache, indptr, indices, last_page_len = tensors
    clear_kv_tile_env()
    default_wrapper = make_wrapper(
        args.workspace_mb, indptr, indices, last_page_len,
        args.num_qo_heads, args.num_kv_heads, args.head_dim, dtype
    )
    default_out = run_output(default_wrapper, q, kv_cache)
    rows = []
    for kv_tile in KV_TILE_CANDIDATES:
        print(f"[feasibility] KV tile {kv_tile}", flush=True)
        try:
            rows.append(check_candidate(kv_tile, args, dtype, device, default_out, tensors, discovered))
        except Exception as exc:
            rows.append({
                "kv_tile": kv_tile,
                "compile_status": "unknown",
                "launch_status": "unknown",
                "correctness_status": "unknown",
                "final_status": "launch_failed",
                "failure_reason": f"{type(exc).__name__}: {exc}",
                "notes": traceback.format_exc(limit=3),
            })
        finally:
            clear_kv_tile_env()
    return rows


def measure_one(
    kv_len: int,
    mode: str,
    kv_tile: Optional[int],
    tensors: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    args: argparse.Namespace,
    dtype: torch.dtype,
) -> Dict[str, object]:
    q, kv_cache, indptr, indices, last_page_len = tensors
    num_pages = math.ceil(kv_len / PAGE_SIZE)
    set_forced_cta_tile_kv(kv_tile)
    try:
        wrapper = make_wrapper(
            args.workspace_mb, indptr, indices, last_page_len,
            args.num_qo_heads, args.num_kv_heads, args.head_dim, dtype
        )
        stats = cuda_event_stats_ms(lambda: wrapper.run(q, kv_cache), args.warmup, args.repeat)
    finally:
        clear_kv_tile_env()
    return {
        "batch_size": 1,
        "kv_length": kv_len,
        "page_size": PAGE_SIZE,
        "num_pages": num_pages,
        "mode": mode,
        "use_tensor_cores": True,
        "kv_tile": "default_internal" if kv_tile is None else kv_tile,
        "latency_ms": stats["latency_ms"],
        "latency_mean_ms": stats["latency_mean_ms"],
        "latency_median_ms": stats["latency_median_ms"],
        "latency_min_ms": stats["latency_min_ms"],
        "notes": "FlashInfer default split-K and KV tile heuristic" if kv_tile is None else "fixed CTA_TILE_KV; split-K left at default",
    }


def summarize(raw_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    df = pd.DataFrame(raw_rows)
    if df.empty:
        return []
    rows: List[Dict[str, object]] = []
    for kv_len, group in df.groupby("kv_length"):
        default = group[group["mode"] == "default"].sort_values("latency_ms").iloc[0]
        fixed = group[group["mode"] == "fixed_kv_tile"].sort_values("latency_ms")
        if fixed.empty:
            continue
        best = fixed.iloc[0]
        rows.append({
            "batch_size": 1,
            "kv_length": int(kv_len),
            "page_size": PAGE_SIZE,
            "num_pages": int(default["num_pages"]),
            "default_latency_ms": float(default["latency_ms"]),
            "default_kv_tile": str(default["kv_tile"]),
            "best_fixed_latency_ms": float(best["latency_ms"]),
            "best_fixed_kv_tile": int(best["kv_tile"]),
            "speedup": float(default["latency_ms"]) / float(best["latency_ms"]),
        })
    return rows


def plot_outputs(summary_rows: List[Dict[str, object]], raw_rows: List[Dict[str, object]]) -> None:
    plots = ROOT / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summary_rows).sort_values("kv_length")
    if summary.empty:
        return
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(
        summary["kv_length"], summary["best_fixed_kv_tile"],
        color="#2563eb", marker="o", markersize=3, linewidth=1.4, label="best fixed KV tile"
    )
    axes[0].set_ylabel("KV tile size")
    axes[0].set_title("Default vs best fixed KV tile by KV length (Tensor Core, batch size = 1, page size = 16)")
    axes[0].legend()

    axes[1].plot(
        summary["kv_length"], summary["speedup"],
        color="#16a34a", marker="o", markersize=3, linewidth=1.4
    )
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    axes[1].set_xlabel("KV length")
    axes[1].set_ylabel("speedup")
    axes[1].set_title("Speedup of best fixed KV tile over FlashInfer default")
    fig.tight_layout()
    fig.savefig(plots / "fixed_kv_tile_best_vs_default.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(summary["kv_length"], summary["speedup"], color="#16a34a", marker="o", markersize=3, linewidth=1.4)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel("KV length")
    ax.set_ylabel("speedup")
    ax.set_title("Speedup of best fixed KV tile over FlashInfer default")
    fig.tight_layout()
    fig.savefig(plots / "fixed_kv_tile_speedup_only.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(summary["kv_length"], summary["best_fixed_kv_tile"], color="#2563eb", marker="o", markersize=3, linewidth=1.4)
    ax.set_xlabel("KV length")
    ax.set_ylabel("KV tile size")
    ax.set_title("Best fixed KV tile by KV length")
    fig.tight_layout()
    fig.savefig(plots / "best_fixed_kv_tile_only.png", dpi=180)
    plt.close(fig)

    raw = pd.DataFrame(raw_rows)
    fixed = raw[raw["mode"] == "fixed_kv_tile"].copy()
    for kv_len in [512, 2048, 4096, 8192]:
        sub = fixed[fixed["kv_length"] == kv_len].sort_values("kv_tile")
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar([str(int(x)) for x in sub["kv_tile"]], sub["latency_ms"], color="#2563eb")
        ax.set_xlabel("KV tile")
        ax.set_ylabel("latency ms")
        ax.set_title(f"Fixed KV tile latency at KV length {kv_len}")
        fig.tight_layout()
        fig.savefig(plots / f"fixed_kv_tile_latency_bar_kv{kv_len}.png", dpi=180)
        plt.close(fig)


def write_readme(
    env: Dict[str, object],
    feasibility: List[Dict[str, object]],
    summary: List[Dict[str, object]],
    errors: List[Dict[str, object]],
) -> None:
    successful = [int(r["kv_tile"]) for r in feasibility if r["final_status"] == "success"]
    failed = [r for r in feasibility if r["final_status"] != "success"]
    lines = [
        "# Tensor Core Fixed KV Tile Dispatch Scan",
        "",
        "## Purpose",
        "Tensor Core paged decode attention에서 KV tile dispatch 후보를 8의 배수 8~128까지 시도하고, split-K는 FlashInfer default heuristic 그대로 둔 상태에서 fixed KV tile 성능을 비교했다.",
        "",
        "## Fixed Conditions",
        "- batch size = 1",
        "- page size = 16",
        "- KV length = 128~8192 stride 128",
        "- model setting = Llama3 8B (`num_qo_heads=32`, `num_kv_heads=8`, `head_dim=128`)",
        "- `use_tensor_cores=True`, `backend='fa2'`",
        "- split-K = default; `fixed_split_size`/`fixed_split_k`를 사용하지 않음",
        "",
        "## Dispatch Extension",
        "- Tensor Core decode wrapper는 `flashinfer/decode.py`에서 FA2 batch prefill module을 호출한다.",
        "- 실질 KV tile은 `include/flashinfer/attention/prefill.cuh`의 `CTA_TILE_KV = NUM_MMA_KV * NUM_WARPS_KV * 16`이다.",
        "- `FLASHINFER_FORCE_CTA_TILE_KV`를 읽어 `NUM_MMA_KV`를 강제하는 기존 훅을 사용했다.",
        "- `include/flashinfer/utils.cuh`의 `DISPATCH_NUM_MMA_KV`를 수정해서 강제 모드에서는 `NUM_MMA_KV=1..8`을 정확히 dispatch하게 했다. 기존처럼 3/5/6/7이 2/4로 내려가는 silent fallback을 제거했다.",
        "- `include/flashinfer/attention/prefill.cuh`도 요청 KV tile이 현재 Tensor Core tile granularity에 맞지 않으면 default로 조용히 되돌아가지 않고 실패하도록 바꿨다.",
        "- 이 조건에서 발견된 `cta_tile_q=16`, `NUM_WARPS_KV=4`라서 Tensor Core MMA granularity는 `NUM_WARPS_KV*16=64` tokens이다.",
        "- 따라서 8~128 후보를 모두 시도했지만 실제 compile-time template으로 표현 가능한 값은 64와 128뿐이다. 나머지는 Tensor Core MMA granularity 때문에 `compile_failed`로 기록했다.",
        "- FlashInfer default 내부 KV tile은 plan info/API로 노출되지 않아 `default_internal`로 기록했고, top plot에는 best fixed KV tile만 표시했다.",
        "",
        "## Environment",
    ]
    for key, value in env.items():
        lines.append(f"- {key}: {value}")

    lines += [
        "",
        "## Feasibility",
        f"- successful candidates: {successful}",
        f"- failed candidates: {[int(r['kv_tile']) for r in failed]}",
    ]
    if failed:
        lines.append("- failure pattern: candidates not divisible by the discovered 64-token Tensor Core KV MMA unit cannot map to integer `NUM_MMA_KV`.")

    if summary:
        speeds = [float(r["speedup"]) for r in summary]
        best = max(summary, key=lambda r: float(r["speedup"]))
        over_one = [r for r in summary if float(r["speedup"]) > 1.0]
        best_tiles = sorted(set(int(r["best_fixed_kv_tile"]) for r in summary))
        short = [r for r in summary if int(r["kv_length"]) <= 1024]
        long = [r for r in summary if int(r["kv_length"]) >= 4096]
        lines += [
            "",
            "## Result Summary",
            f"- mean speedup: {statistics.fmean(speeds):.4f}x",
            f"- median speedup: {statistics.median(speeds):.4f}x",
            f"- max speedup: {float(best['speedup']):.4f}x at KV={best['kv_length']} with fixed KV tile={best['best_fixed_kv_tile']}",
            f"- speedup > 1.0 points: {len(over_one)} / {len(summary)}",
            f"- best fixed KV tile values used: {best_tiles}",
        ]
        if short:
            lines.append(f"- short KV (<=1024) mean speedup: {statistics.fmean(float(r['speedup']) for r in short):.4f}x")
        if long:
            lines.append(f"- long KV (>=4096) mean speedup: {statistics.fmean(float(r['speedup']) for r in long):.4f}x")

    lines += [
        "",
        "## Outputs",
        "- `kv_tile_feasibility.csv`",
        "- `raw_results.csv`",
        "- `summary_best_by_kv_length.csv`",
        "- `plots/fixed_kv_tile_best_vs_default.png`",
        "- `plots/fixed_kv_tile_speedup_only.png`",
        "- `plots/best_fixed_kv_tile_only.png`",
        "- optional per-length latency bars: `plots/fixed_kv_tile_latency_bar_kv*.png`",
        "",
        "## Notes",
        "- Measurement uses CUDA events with warmup/repeat and explicit CUDA synchronization.",
        "- Correctness compares each fixed KV tile output against FlashInfer default Tensor Core output on the same tensors.",
        f"- benchmark errors: {len(errors)} entries in `errors.json`.",
    ]
    (ROOT / "README.md").write_text("\n".join(lines) + "\n")


def collect_env(args: argparse.Namespace, discovered: Dict[str, int]) -> Dict[str, object]:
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
        "batch_size": 1,
        "page_size": PAGE_SIZE,
        "kv_lengths": f"{args.kv_start}..{args.kv_end} step {args.kv_step}",
        "kv_tile_candidates": KV_TILE_CANDIDATES,
        "num_qo_heads": args.num_qo_heads,
        "num_kv_heads": args.num_kv_heads,
        "head_dim": args.head_dim,
        "dtype": args.dtype,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "discovered_cta_tile_q": discovered["cta_tile_q"],
        "discovered_mma_tile_kv": discovered["mma_tile_kv"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kv-start", type=int, default=128)
    parser.add_argument("--kv-end", type=int, default=8192)
    parser.add_argument("--kv-step", type=int, default=128)
    parser.add_argument("--feasibility-kv-len", type=int, default=512)
    parser.add_argument("--num-qo-heads", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--workspace-mb", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.smoke:
        args.kv_start = 128
        args.kv_end = 512
        args.kv_step = 128
        args.warmup = min(args.warmup, 3)
        args.repeat = min(args.repeat, 5)
    if args.num_qo_heads % args.num_kv_heads != 0:
        raise ValueError("--num-qo-heads must be divisible by --num-kv-heads")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    clear_kv_tile_env()

    start = time.time()
    discovered = discover_default_plan(args, dtype, device)
    env = collect_env(args, discovered)
    (ROOT / "env_info.json").write_text(json.dumps(env, indent=2, default=str))

    feasibility = feasibility_scan(args, dtype, device, discovered)
    write_csv(
        ROOT / "kv_tile_feasibility.csv",
        feasibility,
        ["kv_tile", "compile_status", "launch_status", "correctness_status", "final_status", "failure_reason", "notes"],
    )
    success_tiles = [int(r["kv_tile"]) for r in feasibility if r["final_status"] == "success"]
    if not success_tiles:
        raise RuntimeError("no KV tile candidates passed feasibility")

    raw_rows: List[Dict[str, object]] = []
    errors: List[Dict[str, object]] = []
    kv_lengths = list(range(args.kv_start, args.kv_end + 1, args.kv_step))
    for idx, kv_len in enumerate(kv_lengths, 1):
        print(f"[benchmark] {idx}/{len(kv_lengths)} KV={kv_len}", flush=True)
        tensors = make_inputs(kv_len, args.num_qo_heads, args.num_kv_heads, args.head_dim, dtype, device)
        try:
            raw_rows.append(measure_one(kv_len, "default", None, tensors, args, dtype))
        except Exception as exc:
            errors.append({"kv_length": kv_len, "mode": "default", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=5)})
            continue
        for kv_tile in success_tiles:
            try:
                raw_rows.append(measure_one(kv_len, "fixed_kv_tile", kv_tile, tensors, args, dtype))
            except Exception as exc:
                errors.append({"kv_length": kv_len, "mode": "fixed_kv_tile", "kv_tile": kv_tile, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=5)})
        write_csv(ROOT / "raw_results.csv", raw_rows)
        write_csv(ROOT / "summary_best_by_kv_length.csv", summarize(raw_rows))
        (ROOT / "errors.json").write_text(json.dumps(errors, indent=2))
        del tensors
        torch.cuda.empty_cache()

    summary = summarize(raw_rows)
    write_csv(ROOT / "raw_results.csv", raw_rows)
    write_csv(ROOT / "summary_best_by_kv_length.csv", summary)
    plot_outputs(summary, raw_rows)
    (ROOT / "errors.json").write_text(json.dumps(errors, indent=2))
    write_readme(env, feasibility, summary, errors)
    elapsed = time.time() - start
    (ROOT / "run.log").write_text(
        f"completed in {elapsed:.1f}s\nsuccessful_tiles={success_tiles}\nwarmup={args.warmup}\nrepeat={args.repeat}\nerrors={len(errors)}\n"
    )
    print(f"Completed in {elapsed:.1f}s; outputs: {ROOT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
