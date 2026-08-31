"""
Phase A, kernel 1: matrix multiply.

Two implementations of the same operation:
  - torch_matmul: whatever PyTorch/cuBLAS does by default
  - triton_matmul: a hand-written Triton kernel

The point isn't that your Triton kernel will beat cuBLAS (it almost
certainly won't beat NVIDIA's hand-tuned library on a first attempt --
that's fine and expected). The point is instrumenting BOTH so you can
see exactly where the time goes and why, using the roofline math in
roofline.py.

Run this file directly for a quick smoke test:
    python -m roofline_bench.matmul
"""

import torch

try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False


def matmul_flops(m: int, n: int, k: int) -> float:
    """A matmul of (m,k) @ (k,n) does 2*m*n*k FLOPs (one multiply +
    one add per element of the k-dimension dot product)."""
    return 2.0 * m * n * k


def matmul_bytes(m: int, n: int, k: int, dtype_bytes: int = 2) -> float:
    """Bytes moved reading both inputs and writing the output once.
    This is a lower bound -- it assumes perfect reuse/tiling and no
    redundant re-reads, which is exactly what separates a good kernel
    from a naive one."""
    return dtype_bytes * (m * k + k * n + m * n)


def torch_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a @ b


if TRITON_AVAILABLE:
    _AUTOTUNE_CONFIGS = [
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4),
    ]

    @triton.autotune(configs=_AUTOTUNE_CONFIGS, key=["M", "N", "K"])
    @triton.jit
    def _matmul_kernel(
        a_ptr, b_ptr, c_ptr,
        M, N, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        """Minimal tiled matmul kernel. Each program instance computes
        one BLOCK_M x BLOCK_N tile of the output by looping over the
        K dimension in BLOCK_K chunks -- this is literally the
        systolic-style reuse pattern from the diagram: load a tile
        once, reuse it across the accumulation loop, write once."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            a = tl.load(a_ptrs, mask=offs_k[None, :] + k < K, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[:, None] + k < K, other=0.0)
            acc += tl.dot(a, b)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, acc.to(tl.float16), mask=mask)

    # Diagnostic (autotune internal timing vs. direct re-measurement) showed
    # the per-call autotune cache-lookup overhead dominates at small shapes,
    # not the config it picks. Below this threshold, skip the autotune
    # wrapper entirely and launch the kernel directly with the plain
    # baseline config; above it, autotuning's own gains outweigh the wrapper
    # overhead.
    _SMALL_SHAPE_MAX = 1024
    _BASELINE_BLOCK_M, _BASELINE_BLOCK_N, _BASELINE_BLOCK_K = 64, 64, 32

    def triton_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        M, K = a.shape
        K2, N = b.shape
        assert K == K2
        c = torch.empty((M, N), device=a.device, dtype=torch.float16)
        if max(M, N, K) <= _SMALL_SHAPE_MAX:
            grid = (triton.cdiv(M, _BASELINE_BLOCK_M), triton.cdiv(N, _BASELINE_BLOCK_N))
            _matmul_kernel.fn[grid](
                a, b, c,
                M, N, K,
                a.stride(0), a.stride(1),
                b.stride(0), b.stride(1),
                c.stride(0), c.stride(1),
                BLOCK_M=_BASELINE_BLOCK_M, BLOCK_N=_BASELINE_BLOCK_N, BLOCK_K=_BASELINE_BLOCK_K,
                num_warps=4,
            )
        else:
            grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]), triton.cdiv(N, META["BLOCK_N"]))
            _matmul_kernel[grid](
                a, b, c,
                M, N, K,
                a.stride(0), a.stride(1),
                b.stride(0), b.stride(1),
                c.stride(0), c.stride(1),
            )
        return c
else:
    def triton_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("Triton isn't installed. This only runs on a CUDA GPU: "
                            "pip install triton (Linux + Nvidia GPU required, so "
                            "this needs Modal or a real GPU box, not local dev).")


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("No CUDA GPU available -- this file needs to run on Modal/a GPU box.")
    else:
        torch.manual_seed(0)
        m, n, k = 2048, 2048, 2048
        a = torch.randn(m, k, device="cuda", dtype=torch.float16)
        b = torch.randn(k, n, device="cuda", dtype=torch.float16)

        out_torch = torch_matmul(a, b)
        out_triton = triton_matmul(a, b)
        max_diff = (out_torch - out_triton).abs().max().item()
        print(f"Max difference between torch and triton output: {max_diff:.4f}")
        print("(should be small -- fp16 accumulation error, not a bug, if it's under ~1.0)")
