"""
Phase A, kernel 3: fused attention (mini FlashAttention).

Two implementations of scaled dot-product attention:
  - naive_attention: QK^T, softmax, then @V, materializing the full
    (seq_len x seq_len) attention matrix in HBM between each step.
  - triton_attention: a fused Triton kernel using online softmax
    (FlashAttention-style) -- Q/K/V are each read once, the output is
    written once, and the full seq_len x seq_len matrix is never
    materialized.

Unlike matmul (better tiling of the same computation) and softmax
(fusing existing passes into one), this kernel trades EXTRA compute
for LESS memory traffic. Processing K/V in blocks means recomputing
and rescaling partial softmax statistics (a running max and running
sum of exponentials per query row) every time a new K/V block shifts
the max -- strictly more arithmetic than a single clean softmax pass.
The payoff is that the (seq_len x seq_len) score matrix, which for
long sequences is the dominant source of memory traffic, is never
written to or read from HBM at all.

This is deliberately the simple, non-causal, single-config version of
FlashAttention -- no causal masking, no autotuning, no backward pass.
Online-softmax recurrence, following Triton's own fused-attention
tutorial's forward pass (with the exp2/log2 hardware speed trick
dropped in favor of plain tl.exp, for readability -- mathematically
identical):
  m_ij = max(m_i, rowmax(qk))          # new running max
  p = exp(qk - m_ij)                    # this block's probabilities
  alpha = exp(m_i - m_ij)               # rescale factor for the old state
  l_i = l_i * alpha + rowsum(p)         # rescaled running sum + this block's sum
  acc = acc * alpha + p @ v_block       # rescaled accumulator + this block's contribution
  m_i = m_ij
After the last K/V block: acc = acc / l_i (final normalization).

Run this file directly for a quick smoke test:
    python -m roofline_bench.attention
"""

import torch

try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False


def attention_flops(batch: int, n_heads: int, seq_len: int, head_dim: int) -> float:
    """QK^T and P@V are each a (seq_len x head_dim) @ (head_dim x
    seq_len)-shaped matmul (2*seq_len^2*head_dim FLOPs), done once per
    batch*head."""
    return 4.0 * batch * n_heads * seq_len * seq_len * head_dim


def attention_bytes(batch: int, n_heads: int, seq_len: int, head_dim: int, dtype_bytes: int = 2) -> float:
    """Bytes moved reading Q, K, V once each and writing the output
    once. Same lower-bound convention as matmul_bytes/softmax_bytes:
    this is what a perfectly fused kernel moves. The seq_len x seq_len
    score matrix naive_attention materializes is NOT counted here, so
    naive_attention's measured % of roofline directly reflects the
    cost of that extra traffic."""
    return dtype_bytes * 4.0 * batch * n_heads * seq_len * head_dim


def naive_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sm_scale: float) -> torch.Tensor:
    """q, k, v: (batch, n_heads, seq_len, head_dim). Standard
    reference semantics: materializes the full (seq_len x seq_len)
    score matrix."""
    scores = torch.matmul(q, k.transpose(-2, -1)) * sm_scale
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v)


if TRITON_AVAILABLE:
    @triton.jit
    def _attn_kernel(
        q_ptr, k_ptr, v_ptr, o_ptr,
        stride_qz, stride_qh, stride_qm, stride_qd,
        stride_kz, stride_kh, stride_kn, stride_kd,
        stride_vz, stride_vh, stride_vn, stride_vd,
        stride_oz, stride_oh, stride_om, stride_od,
        n_heads, seq_len,
        sm_scale,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
    ):
        """One program per (query block, batch*head). Keeps a Q block
        resident in SRAM and streams over K/V blocks, maintaining a
        running max (m_i) and running sum (l_i) per query row so the
        (seq_len x seq_len) score matrix is never written to HBM --
        only one BLOCK_M x BLOCK_N tile of it exists at a time,
        entirely on-chip."""
        start_m = tl.program_id(0)
        off_z = tl.program_id(1) // n_heads
        off_h = tl.program_id(1) % n_heads

        q_ptr += off_z * stride_qz + off_h * stride_qh
        k_ptr += off_z * stride_kz + off_h * stride_kh
        v_ptr += off_z * stride_vz + off_h * stride_vh
        o_ptr += off_z * stride_oz + off_h * stride_oh

        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)

        q_ptrs = q_ptr + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=offs_m[:, None] < seq_len, other=0.0)

        m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        for start_n in range(0, seq_len, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)

            k_ptrs = k_ptr + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
            k = tl.load(k_ptrs, mask=offs_n[:, None] < seq_len, other=0.0)

            qk = tl.dot(q, tl.trans(k)) * sm_scale
            qk = tl.where(offs_n[None, :] < seq_len, qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)

            v_ptrs = v_ptr + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
            v = tl.load(v_ptrs, mask=offs_n[:, None] < seq_len, other=0.0)

            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij

        acc = acc / l_i[:, None]

        o_ptrs = o_ptr + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
        tl.store(o_ptrs, acc.to(tl.float16), mask=offs_m[:, None] < seq_len)

    def triton_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sm_scale: float) -> torch.Tensor:
        batch, n_heads, seq_len, head_dim = q.shape
        o = torch.empty_like(q)
        BLOCK_M, BLOCK_N = 64, 64
        grid = (triton.cdiv(seq_len, BLOCK_M), batch * n_heads)
        _attn_kernel[grid](
            q, k, v, o,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            o.stride(0), o.stride(1), o.stride(2), o.stride(3),
            n_heads, seq_len,
            sm_scale,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_DIM=head_dim,
        )
        return o
else:
    def triton_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sm_scale: float) -> torch.Tensor:
        raise RuntimeError("Triton isn't installed. This only runs on a CUDA GPU: "
                            "pip install triton (Linux + Nvidia GPU required, so "
                            "this needs Modal or a real GPU box, not local dev).")


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("No CUDA GPU available -- this file needs to run on Modal/a GPU box.")
    else:
        torch.manual_seed(0)
        batch, n_heads, seq_len, head_dim = 2, 8, 1024, 64
        sm_scale = head_dim ** -0.5
        q = torch.randn(batch, n_heads, seq_len, head_dim, device="cuda", dtype=torch.float16)
        k = torch.randn(batch, n_heads, seq_len, head_dim, device="cuda", dtype=torch.float16)
        v = torch.randn(batch, n_heads, seq_len, head_dim, device="cuda", dtype=torch.float16)

        out_naive = naive_attention(q, k, v, sm_scale)
        out_triton = triton_attention(q, k, v, sm_scale)
        max_diff = (out_naive - out_triton).abs().max().item()
        print(f"Max difference between naive and triton output: {max_diff:.4f}")
        print("(should be small -- fp16 rounding across more floating-point ops "
              "than a single softmax pass, not a bug, if it's under ~0.05)")
