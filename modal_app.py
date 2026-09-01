"""
Modal entrypoint: runs the benchmark sweep on a real A100, since local
dev machines here don't have a CUDA GPU (Triton needs Nvidia/AMD, no
Apple Silicon support).

Setup (one-time):
    pip install modal
    modal token new      # links your account / credits via browser

Run:
    modal run modal_app.py

This builds the image once (cached after the first run), spins up an
A100 for the duration of run_benchmark(), streams output back to your
terminal, and tears the container down when it's done. You're billed
only for the seconds the function actually runs, not for idle time.
"""

import modal

app = modal.App("roofline-bench")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "triton")
    .add_local_python_source("roofline_bench")
)


@app.function(gpu="A100", image=image, timeout=600)
def run_benchmark():
    from roofline_bench.benchmark import (
        run_matmul_sweep, run_softmax_sweep, run_attention_sweep, run_layernorm_sweep,
    )
    results = []
    results += run_matmul_sweep()
    results += run_softmax_sweep()
    results += run_attention_sweep()
    results += run_layernorm_sweep()
    return results


@app.function(gpu="A100", image=image, timeout=300)
def run_correctness_check():
    """Quick sanity check: does each Triton kernel match its reference?
    Run this first, before the full benchmark sweep, so a broken
    kernel fails fast instead of burning GPU time on a sweep you
    can't trust."""
    import torch
    from roofline_bench.matmul import torch_matmul, triton_matmul
    from roofline_bench.softmax import torch_softmax, triton_softmax
    from roofline_bench.attention import naive_attention, triton_attention
    from roofline_bench.layernorm import naive_layernorm, triton_layernorm

    torch.manual_seed(0)

    m, n, k = 2048, 2048, 2048
    a = torch.randn(m, k, device="cuda", dtype=torch.float16)
    b = torch.randn(k, n, device="cuda", dtype=torch.float16)
    matmul_diff = (torch_matmul(a, b) - triton_matmul(a, b)).abs().max().item()
    print(f"[matmul] max difference: {matmul_diff:.4f} (ok if under ~1.0, fp16 accumulation)")

    n_rows, n_cols = 4096, 2048
    x = torch.randn(n_rows, n_cols, device="cuda", dtype=torch.float16)
    softmax_diff = (torch_softmax(x) - triton_softmax(x)).abs().max().item()
    print(f"[softmax] max difference: {softmax_diff:.4f} (ok if under ~0.01, fp16 rounding)")

    batch, n_heads, seq_len, head_dim = 2, 8, 2048, 64
    sm_scale = head_dim ** -0.5
    q = torch.randn(batch, n_heads, seq_len, head_dim, device="cuda", dtype=torch.float16)
    k_ = torch.randn(batch, n_heads, seq_len, head_dim, device="cuda", dtype=torch.float16)
    v = torch.randn(batch, n_heads, seq_len, head_dim, device="cuda", dtype=torch.float16)
    attention_diff = (naive_attention(q, k_, v, sm_scale) - triton_attention(q, k_, v, sm_scale)).abs().max().item()
    print(f"[attention] max difference: {attention_diff:.4f} (ok if under ~0.05, online-softmax rounding)")

    n_rows, n_cols = 4096, 2048
    x = torch.randn(n_rows, n_cols, device="cuda", dtype=torch.float16)
    weight = torch.randn(n_cols, device="cuda", dtype=torch.float16)
    bias = torch.randn(n_cols, device="cuda", dtype=torch.float16)
    layernorm_diff = (naive_layernorm(x, weight, bias) - triton_layernorm(x, weight, bias)).abs().max().item()
    print(f"[layernorm] max difference: {layernorm_diff:.4f} (ok if under ~0.02, fp16 rounding)")

    return {
        "matmul": matmul_diff, "softmax": softmax_diff,
        "attention": attention_diff, "layernorm": layernorm_diff,
    }


@app.local_entrypoint()
def main(check_only: bool = False):
    """
    modal run modal_app.py                  -> correctness check, then full sweep
    modal run modal_app.py --check-only      -> correctness check only
    """
    diffs = run_correctness_check.remote()
    if (diffs["matmul"] > 1.0 or diffs["softmax"] > 0.01
            or diffs["attention"] > 0.05 or diffs["layernorm"] > 0.02):
        print(f"Correctness check failed ({diffs}), skipping benchmark sweep.")
        return
    if not check_only:
        run_benchmark.remote()


@app.local_entrypoint()
def save_dashboard_data(out: str = "benchmark_results.json"):
    """
    modal run modal_app.py::save_dashboard_data

    Runs all three sweeps and writes the combined roofline results to
    a local JSON file for roofline_bench/dashboard.py to read. This is
    the one GPU spend the dashboard needs -- rerun it only when a
    kernel changes; roofline_bench/dashboard.py itself reads the cached
    file with no further Modal cost.
    """
    import json
    results = run_benchmark.remote()
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {len(results)} results to {out}")
