"""
Phase A harness: run each matmul implementation across a range of
sizes, time it properly (GPU warmup + CUDA event timing, not wall
clock -- wall clock will lie to you on async GPU code), and feed the
result through the roofline analysis.

Usage (on Modal / a GPU box):
    python -m roofline_bench.benchmark
"""

import torch

from roofline_bench.gpu_specs import GPUS, detect_gpu
from roofline_bench.matmul import torch_matmul, triton_matmul, matmul_flops, matmul_bytes
from roofline_bench.softmax import torch_softmax, triton_softmax, softmax_flops, softmax_bytes
from roofline_bench.roofline import KernelMeasurement, analyze, print_report


def time_kernel(fn, *args, warmup: int = 10, iters: int = 50) -> float:
    """Proper GPU timing: warm up first (first call always includes
    kernel compilation / cache-cold overhead), then use CUDA events
    (not time.time(), which doesn't wait for the GPU to finish)."""
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(iters):
        fn(*args)
    end.record()
    torch.cuda.synchronize()

    return (start.elapsed_time(end) / 1000.0) / iters  # ms -> s, averaged


def run_matmul_sweep(sizes=(512, 1024, 2048, 4096)):
    gpu_key = detect_gpu()
    gpu = GPUS[gpu_key]
    print(f"Detected GPU: {gpu.name}\n")

    results = []
    for size in sizes:
        m = n = k = size
        a = torch.randn(m, k, device="cuda", dtype=torch.float16)
        b = torch.randn(k, n, device="cuda", dtype=torch.float16)

        flops = matmul_flops(m, n, k)
        nbytes = matmul_bytes(m, n, k)

        torch_time = time_kernel(torch_matmul, a, b)
        torch_result = analyze(
            KernelMeasurement(f"torch_matmul ({size}^3)", flops, nbytes, torch_time),
            gpu,
        )
        results.append(torch_result)
        print_report(torch_result)

        try:
            triton_time = time_kernel(triton_matmul, a, b)
            triton_result = analyze(
                KernelMeasurement(f"triton_matmul ({size}^3)", flops, nbytes, triton_time),
                gpu,
            )
            results.append(triton_result)
            print_report(triton_result)
        except RuntimeError as e:
            print(f"\nSkipping Triton kernel: {e}")

    return results


def run_softmax_sweep(n_rows: int = 4096, n_cols_values=(512, 1024, 2048, 4096)):
    """Rows fixed at 4096 (a representative batch*seqlen-style row
    count), sweeping n_cols over the same values matmul's sweep uses
    (vocab/hidden-dim-style row lengths), so the two sweeps are
    directly comparable in scale."""
    gpu_key = detect_gpu()
    gpu = GPUS[gpu_key]
    print(f"Detected GPU: {gpu.name}\n")

    results = []
    for n_cols in n_cols_values:
        x = torch.randn(n_rows, n_cols, device="cuda", dtype=torch.float16)

        flops = softmax_flops(n_rows, n_cols)
        nbytes = softmax_bytes(n_rows, n_cols)

        torch_time = time_kernel(torch_softmax, x)
        torch_result = analyze(
            KernelMeasurement(f"torch_softmax ({n_rows}x{n_cols})", flops, nbytes, torch_time),
            gpu,
        )
        results.append(torch_result)
        print_report(torch_result)

        try:
            triton_time = time_kernel(triton_softmax, x)
            triton_result = analyze(
                KernelMeasurement(f"triton_softmax ({n_rows}x{n_cols})", flops, nbytes, triton_time),
                gpu,
            )
            results.append(triton_result)
            print_report(triton_result)
        except RuntimeError as e:
            print(f"\nSkipping Triton kernel: {e}")

    return results


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("No CUDA GPU available -- run this via Modal (modal run modal_app.py) "
              "or any box with an Nvidia GPU.")
    else:
        run_matmul_sweep()
        run_softmax_sweep()
