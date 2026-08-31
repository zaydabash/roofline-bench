"""
Phase A, kernel 4: layer norm.

Row-wise layer normalization over a 2D (n_rows, n_cols) tensor, with a
learned per-column weight and bias (the actual `nn.LayerNorm` op, not
just normalization). Two implementations:
  - naive_layernorm: mean, then variance (needs the mean first), then
    normalize and apply the affine (weight/bias) transform -- three
    separate torch ops, each its own kernel launch with a full read/
    write round trip to HBM.
  - triton_layernorm: a fused Triton kernel.

Since our sweep sizes fit an entire row in one Triton block (same
convention softmax.py uses), the fused kernel loads the row into
registers ONCE and computes mean, variance, and the normalized+affine
output all from that single resident tile -- one HBM read, one HBM
write, no re-reads. This is the simple two-step mean-then-variance
reduction from Triton's own layer norm tutorial (not Welford's
single-pass streaming algorithm -- Welford exists for when you can't
hold the whole reduction in memory at once, which isn't the case here
since the row is already resident):
  mean = sum(x) / N
  var  = sum((x - mean)^2) / N
  rstd = 1 / sqrt(var + eps)
  y    = (x - mean) * rstd * weight + bias

The subtle, bug-prone part: when N isn't a multiple of BLOCK_SIZE, the
padded lanes must have their DEVIATION (x - mean) masked to zero
before squaring -- not just the raw load. Masking only the load and
then subtracting mean turns each padded lane into (0 - mean), which
silently inflates the variance sum with `mean^2` per padded lane
without ever raising an error.

Run this file directly for a quick smoke test:
    python -m roofline_bench.layernorm
"""

import torch

try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False


def layernorm_flops(n_rows: int, n_cols: int) -> float:
    """Approximate elementwise op count: 1 add/element for the mean
    sum, 3 for variance (subtract, square, add), 3 for the
    normalize+affine step (multiply by rstd, multiply by weight, add
    bias) -- 7 ops per element. Same approximate-op-counting
    convention as softmax_flops."""
    return 7.0 * n_rows * n_cols


def layernorm_bytes(n_rows: int, n_cols: int, dtype_bytes: int = 2) -> float:
    """Bytes moved reading the input once and writing the output
    once. Same lower-bound convention as matmul_bytes/softmax_bytes;
    the weight/bias vectors are O(n_cols), negligible next to the
    O(n_rows * n_cols) input/output traffic, same simplification
    softmax_bytes makes."""
    return dtype_bytes * 2 * n_rows * n_cols


def naive_layernorm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """x: (n_rows, n_cols), weight/bias: (n_cols,). Three separate
    passes: mean, then variance (needs the mean), then normalize +
    affine. Computed in fp32 internally (matching triton_layernorm,
    and how torch_matmul/torch_softmax's fused CUDA kernels already
    accumulate for fp16 inputs) so the comparison isolates pass count
    -- the actual thing being measured -- rather than precision."""
    x32 = x.to(torch.float32)
    mean = x32.mean(dim=1, keepdim=True)
    var = ((x32 - mean) ** 2).mean(dim=1, keepdim=True)
    x_hat = (x32 - mean) / torch.sqrt(var + eps)
    return (x_hat * weight.to(torch.float32) + bias.to(torch.float32)).to(x.dtype)


if TRITON_AVAILABLE:
    @triton.jit
    def _layernorm_kernel(
        x_ptr, y_ptr, w_ptr, b_ptr,
        row_stride,
        n_cols,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        """One program per row. Loads the whole row into SRAM once,
        computes mean/variance/normalize+affine entirely on-chip in
        fp32, and writes the result back once."""
        row = tl.program_id(0)
        row_ptr = x_ptr + row * row_stride

        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        x = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        mean = tl.sum(x, axis=0) / n_cols
        diff = tl.where(mask, x - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / n_cols
        rstd = 1.0 / tl.sqrt(var + eps)
        x_hat = diff * rstd

        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = x_hat * w + b

        out_row_ptr = y_ptr + row * row_stride
        tl.store(out_row_ptr + cols, y.to(tl.float16), mask=mask)

    def triton_layernorm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        n_rows, n_cols = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        grid = (n_rows,)
        _layernorm_kernel[grid](
            x, y, weight, bias,
            x.stride(0),
            n_cols,
            eps,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=4,
        )
        return y
else:
    def triton_layernorm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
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
        weight = torch.randn(n_cols, device="cuda", dtype=torch.float16)
        bias = torch.randn(n_cols, device="cuda", dtype=torch.float16)

        out_naive = naive_layernorm(x, weight, bias)
        out_triton = triton_layernorm(x, weight, bias)
        max_diff = (out_naive - out_triton).abs().max().item()
        print(f"Max difference between naive and triton output: {max_diff:.4f}")
        print("(should be small -- fp16 rounding, not a bug, if it's under ~0.02)")
