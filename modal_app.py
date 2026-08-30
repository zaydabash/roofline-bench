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
    from roofline_bench.benchmark import run_matmul_sweep
    return run_matmul_sweep()


@app.function(gpu="A100", image=image, timeout=300)
def run_correctness_check():
    """Quick sanity check: does the Triton kernel match PyTorch's
    output? Run this first, before the full benchmark sweep, so a
    broken kernel fails fast instead of burning GPU time on a sweep
    you can't trust."""
    import torch
    from roofline_bench.matmul import torch_matmul, triton_matmul

    torch.manual_seed(0)
    m, n, k = 2048, 2048, 2048
    a = torch.randn(m, k, device="cuda", dtype=torch.float16)
    b = torch.randn(k, n, device="cuda", dtype=torch.float16)

    out_torch = torch_matmul(a, b)
    out_triton = triton_matmul(a, b)
    max_diff = (out_torch - out_triton).abs().max().item()
    print(f"Max difference between torch and triton output: {max_diff:.4f}")
    print("(should be small -- fp16 accumulation error, not a bug, if under ~1.0)")
    return max_diff


@app.local_entrypoint()
def main(check_only: bool = False):
    """
    modal run modal_app.py                  -> correctness check, then full sweep
    modal run modal_app.py --check-only      -> correctness check only
    """
    diff = run_correctness_check.remote()
    if diff > 1.0:
        print(f"Correctness check failed (max diff {diff:.4f}), skipping benchmark sweep.")
        return
    if not check_only:
        run_benchmark.remote()
