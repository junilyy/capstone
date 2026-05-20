import argparse
import csv
import math
import os
import statistics
import sys
from pathlib import Path

os.environ["PATH"] = f"{Path(sys.executable).parent}:{os.environ.get('PATH', '')}"

import matplotlib.pyplot as plt
import pandas as pd
import torch
from flashinfer import prefill as flashinfer_prefill


MODEL_SPECS = {
    "llama3_8b": {"q_heads": 32, "kv_heads": 8, "head_dim": 128},
    "llama3_70b": {"q_heads": 64, "kv_heads": 8, "head_dim": 128},
    "mistral_7b": {"q_heads": 32, "kv_heads": 8, "head_dim": 128},
    "llama2_7b": {"q_heads": 32, "kv_heads": 32, "head_dim": 128},
    "qwen2_5_7b": {"q_heads": 28, "kv_heads": 4, "head_dim": 128},
    "qwen2_5_32b": {"q_heads": 40, "kv_heads": 8, "head_dim": 128},
}

CUSTOM_CASES = {
    16: [64, 128],
    32: [32, 64, 128],
    48: [64, 128],
    64: [16, 32, 64, 128],
    96: [32, 64, 128],
    128: [16, 32, 64, 128],
    192: [16, 32, 64],
    256: [16, 32, 64],
}


def bench_ms(fn, warmup, repeat):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))

    times_sorted = sorted(times)
    p95_idx = min(len(times_sorted) - 1, math.ceil(len(times_sorted) * 0.95) - 1)
    return {
        "median_ms": statistics.median(times),
        "mean_ms": statistics.mean(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "p95_ms": times_sorted[p95_idx],
    }


def run_flashinfer_prefill(q, k, v):
    return flashinfer_prefill.single_prefill_with_kv_cache(
        q,
        k,
        v,
        causal=True,
        kv_layout="NHD",
        pos_encoding_mode="NONE",
    )


def set_default_tiling():
    os.environ.pop("FLASHINFER_FORCE_CTA_TILE_Q", None)
    os.environ.pop("FLASHINFER_FORCE_CTA_TILE_KV", None)
    os.environ.pop("FLASHINFER_FORCE_NUM_MMA_KV", None)


def set_forced_tiling(q_tile, kv_tile):
    os.environ["FLASHINFER_FORCE_CTA_TILE_Q"] = str(q_tile)
    os.environ["FLASHINFER_FORCE_CTA_TILE_KV"] = str(kv_tile)
    os.environ.pop("FLASHINFER_FORCE_NUM_MMA_KV", None)


def make_inputs(seq_len, q_heads, kv_heads, head_dim, dtype, device):
    q = torch.randn(seq_len, q_heads, head_dim, device=device, dtype=dtype)
    k = torch.randn(seq_len, kv_heads, head_dim, device=device, dtype=dtype)
    v = torch.randn(seq_len, kv_heads, head_dim, device=device, dtype=dtype)
    return q, k, v


def make_row(model, seq_len, q_heads, kv_heads, head_dim, dtype, q_tile, kv_tile, label):
    return {
        "model": model,
        "seq_len": seq_len,
        "q_heads": q_heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "dtype": str(dtype),
        "tile_label": label,
        "q_tile": q_tile if q_tile is not None else "",
        "kv_tile": kv_tile if kv_tile is not None else "",
        "status": "ok",
        "error": "",
        "median_ms": "",
        "mean_ms": "",
        "min_ms": "",
        "max_ms": "",
        "p95_ms": "",
        "speedup_vs_default_median": "",
        "speedup_vs_default_mean": "",
    }


def benchmark(args):
    assert torch.cuda.is_available(), "CUDA GPU is required"
    if args.model not in MODEL_SPECS:
        raise ValueError(f"Unknown model {args.model}. Available: {sorted(MODEL_SPECS)}")

    spec = MODEL_SPECS[args.model]
    q_heads = spec["q_heads"]
    kv_heads = spec["kv_heads"]
    head_dim = spec["head_dim"]
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    device = "cuda"
    seq_lens = list(range(args.seq_start, args.seq_end + 1, args.seq_step))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "custom_qkv_tiling_latency.csv"

    fieldnames = list(
        make_row(args.model, 0, q_heads, kv_heads, head_dim, dtype, None, None, "default").keys()
    )
    rows = []

    print("GPU:", torch.cuda.get_device_name(0))
    print("model:", args.model, spec)
    print("seq_lens:", f"{seq_lens[0]}..{seq_lens[-1]} step {args.seq_step}")
    print("warmup/repeat:", args.warmup, args.repeat)
    print("output:", csv_path)

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for seq_len in seq_lens:
            q, k, v = make_inputs(seq_len, q_heads, kv_heads, head_dim, dtype, device)
            default_median = None
            default_mean = None

            for label, q_tile, kv_tile in [("default", None, None)] + [
                (f"Q{q_tile}_KV{kv_tile}", q_tile, kv_tile)
                for q_tile, kv_tiles in CUSTOM_CASES.items()
                for kv_tile in kv_tiles
            ]:
                row = make_row(args.model, seq_len, q_heads, kv_heads, head_dim, dtype, q_tile, kv_tile, label)
                try:
                    if q_tile is None:
                        set_default_tiling()
                    else:
                        set_forced_tiling(q_tile, kv_tile)

                    stats = bench_ms(lambda: run_flashinfer_prefill(q, k, v), args.warmup, args.repeat)
                    row.update(stats)

                    if label == "default":
                        default_median = stats["median_ms"]
                        default_mean = stats["mean_ms"]
                    else:
                        row["speedup_vs_default_median"] = default_median / stats["median_ms"]
                        row["speedup_vs_default_mean"] = default_mean / stats["mean_ms"]

                    print(
                        f"seq={seq_len:4d} {label:12s} "
                        f"median={stats['median_ms']:.4f} ms "
                        f"mean={stats['mean_ms']:.4f} ms"
                    )
                except Exception as exc:
                    row["status"] = "error"
                    row["error"] = str(exc).replace("\n", " ")
                    print(f"seq={seq_len:4d} {label:12s} ERROR {row['error'][:240]}")
                finally:
                    writer.writerow(row)
                    f.flush()
                    rows.append(row)

            del q, k, v
            torch.cuda.empty_cache()

    set_default_tiling()
    return csv_path


def plot_results(csv_path, output_dir):
    output_dir = Path(output_dir)
    df = pd.read_csv(csv_path)
    ok = df[df["status"] == "ok"].copy()
    ok["q_tile"] = pd.to_numeric(ok["q_tile"], errors="coerce")
    ok["kv_tile"] = pd.to_numeric(ok["kv_tile"], errors="coerce")

    default = ok[ok["tile_label"] == "default"][["seq_len", "median_ms"]].rename(
        columns={"median_ms": "default_median_ms"}
    )
    custom = ok[ok["tile_label"] != "default"].merge(default, on="seq_len", how="left")

    fig, axes = plt.subplots(4, 2, figsize=(18, 18), sharex=True)
    axes = axes.flatten()
    q_tiles = list(CUSTOM_CASES.keys())

    for ax, q_tile in zip(axes, q_tiles):
        q_sub = custom[custom["q_tile"] == q_tile].sort_values(["kv_tile", "seq_len"])
        base = default.sort_values("seq_len")
        ax.plot(
            base["seq_len"],
            base["default_median_ms"],
            color="black",
            linestyle="--",
            linewidth=1.8,
            label="FlashInfer default",
        )
        for kv_tile, sub in q_sub.groupby("kv_tile"):
            ax.plot(
                sub["seq_len"],
                sub["median_ms"],
                marker="o",
                markersize=2,
                linewidth=1.2,
                label=f"KV={int(kv_tile)}",
            )
        ax.set_title(f"Forced Q={q_tile}")
        ax.set_ylabel("Median latency (ms)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=2)

    for ax in axes[-2:]:
        ax.set_xlabel("Sequence length")

    fig.suptitle("FlashInfer Default vs Custom Q/KV Tiling Latency", fontsize=16)
    fig.tight_layout(rect=[0, 0.02, 1, 0.98])
    combined = output_dir / "custom_qkv_tiling_latency_8panels.png"
    fig.savefig(combined, dpi=220)
    plt.close(fig)

    for q_tile in q_tiles:
        plt.figure(figsize=(11, 6))
        base = default.sort_values("seq_len")
        plt.plot(
            base["seq_len"],
            base["default_median_ms"],
            color="black",
            linestyle="--",
            linewidth=2.0,
            label="FlashInfer default",
        )
        q_sub = custom[custom["q_tile"] == q_tile].sort_values(["kv_tile", "seq_len"])
        for kv_tile, sub in q_sub.groupby("kv_tile"):
            plt.plot(
                sub["seq_len"],
                sub["median_ms"],
                marker="o",
                markersize=2.5,
                linewidth=1.4,
                label=f"KV={int(kv_tile)}",
            )
        plt.title(f"FlashInfer Default vs Custom Tiling - Q={q_tile}")
        plt.xlabel("Sequence length")
        plt.ylabel("Median latency (ms)")
        plt.grid(True, alpha=0.3)
        plt.legend(ncol=3)
        plt.tight_layout()
        plt.savefig(output_dir / f"custom_qkv_tiling_latency_q{q_tile}.png", dpi=220)
        plt.close()

    summary = (
        custom.groupby(["q_tile", "kv_tile"], dropna=False)
        .agg(
            mean_speedup=("speedup_vs_default_median", "mean"),
            median_speedup=("speedup_vs_default_median", "median"),
            best_speedup=("speedup_vs_default_median", "max"),
            worst_speedup=("speedup_vs_default_median", "min"),
            mean_latency_ms=("median_ms", "mean"),
        )
        .reset_index()
        .sort_values(["mean_speedup"], ascending=False)
    )
    summary.to_csv(output_dir / "custom_qkv_tiling_speedup_summary.csv", index=False)

    return combined


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="llama3_8b")
    parser.add_argument("--seq-start", type=int, default=1024)
    parser.add_argument("--seq-end", type=int, default=8192)
    parser.add_argument("--seq-step", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument(
        "--output-dir",
        default="/root/flashinfervsflashattention/custom_qkv_tiling_results",
    )
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--csv", default="")
    args = parser.parse_args()

    if args.plot_only:
        csv_path = Path(args.csv or Path(args.output_dir) / "custom_qkv_tiling_latency.csv")
    else:
        csv_path = benchmark(args)
    combined = plot_results(csv_path, args.output_dir)
    print(f"saved: {csv_path}")
    print(f"saved: {combined}")


if __name__ == "__main__":
    main()
