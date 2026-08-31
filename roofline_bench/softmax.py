"""
Phase A, kernel 2: softmax.

Row-wise softmax over a 2D (n_rows, n_cols) tensor. Three
implementations:
  - naive_softmax: max, subtract, exp, sum, divide as five separate
    torch ops -- each one its own CUDA kernel launch, each reading
    its input and writing its output back to HBM.
  - torch_softmax: PyTorch's built-in row-wise softmax (already a
    single fused CUDA kernel internally, not the naive version above).
  - triton_softmax: a hand-written, fused Triton kernel.

Softmax is memory-bound: for a row of N elements it does ~5 FLOPs
and moves at best 2 elements (one read, one write) per element, so
arithmetic intensity is a small constant regardless of matrix size
(unlike matmul, where it scales with the size). Every extra HBM pass
in naive_softmax directly costs bandwidth for no extra compute --
the point of the Triton kernel is fusing max, subtract, exp, sum, and
divide into one kernel launch: one read of the row, one write of the
result.

Run this file directly for a quick smoke test:
    python -m roofline_bench.softmax
"""

import torch

try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False


def softmax_flops(n_rows: int, n_cols: int) -> float:
    """Approximate elementwise op count: max-reduce compare, subtract,
    exp, sum-reduce add, divide -- 5 ops per element. (exp is actually
    more expensive than one FLOP; this is the standard op-counting
    convention, same spirit as matmul_flops.)"""
    return 5.0 * n_rows * n_cols


def softmax_bytes(n_rows: int, n_cols: int, dtype_bytes: int = 2) -> float:
    """Bytes moved reading the input once and writing the output once.
    Same lower-bound convention as matmul_bytes: this is what a
    perfectly fused kernel moves, not what naive_softmax actually
    moves (see naive_softmax_bytes)."""
    return dtype_bytes * 2 * n_rows * n_cols


def naive_softmax_bytes(n_rows: int, n_cols: int, dtype_bytes: int = 2) -> float:
    """Actual traffic for the five-separate-ops version below: each
    op reads its input and writes its output. Per the classic
    breakdown (M=n_rows, N=n_cols): reads 5MN+2M elements, writes
    3MN+2M elements, total 8MN+4M."""
    return dtype_bytes * (8.0 * n_rows * n_cols + 4.0 * n_rows)


def naive_softmax(x: torch.Tensor) -> torch.Tensor:
    """Numerically-stabilized softmax written as five separate torch
    ops. Used only to measure the memory traffic a naive
    implementation actually pays -- not part of the roofline sweep,
    since it isn't what torch_softmax calls under the hood."""
    x_max = x.max(dim=1)[0]
    z = x - x_max[:, None]
    numerator = torch.exp(z)
    denominator = numerator.sum(dim=1)
    return numerator / denominator[:, None]


def torch_softmax(x: torch.Tensor) -> torch.Tensor:
    return torch.softmax(x, dim=-1)


if TRITON_AVAILABLE:
    @triton.jit
    def _softmax_kernel(
        output_ptr, input_ptr,
        input_row_stride, output_row_stride,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
    ):
        """One program per row. Loads the whole row into SRAM once,
        does max/subtract/exp/sum/divide entirely on-chip in fp32 for
        numerical stability, and writes the result back once -- the
        fused alternative to naive_softmax's five separate HBM round
        trips."""
        row_idx = tl.program_id(0)
        row_start_ptr = input_ptr + row_idx * input_row_stride

        col_offsets = tl.arange(0, BLOCK_SIZE)
        input_ptrs = row_start_ptr + col_offsets
        mask = col_offsets < n_cols
        row = tl.load(input_ptrs, mask=mask, other=-float("inf")).to(tl.float32)

        row_minus_max = row - tl.max(row, axis=0)
        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator, axis=0)
        softmax_output = (numerator / denominator).to(tl.float16)

        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        tl.store(output_ptrs, softmax_output, mask=mask)

    def triton_softmax(x: torch.Tensor) -> torch.Tensor:
        n_rows, n_cols = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        grid = (n_rows,)
        _softmax_kernel[grid](
            y, x,
            x.stride(0), y.stride(0),
            n_cols,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=4,
        )
        return y
else:
    def triton_softmax(x: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("Triton isn't installed. This only runs on a CUDA GPU: "
                            "pip install triton (Linux + Nvidia GPU required, so "
                            "this needs Modal or a real GPU box, not local dev).")


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("No CUDA GPU available -- this file needs to run on Modal/a GPU box.")
    else:
        torch.manual_seed(0)
        n_rows, n_cols = 4096, 2048
        x = torch.randn(n_rows, n_cols, device="cuda", dtype=torch.float16)

        out_torch = torch_softmax(x)
        out_triton = triton_softmax(x)
        max_diff = (out_torch - out_triton).abs().max().item()
        print(f"Max difference between torch and triton output: {max_diff:.4f}")
        print("(should be small -- fp16 rounding, not a bug, if it's under ~0.01)")
