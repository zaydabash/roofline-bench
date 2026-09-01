# roofline-bench

A small benchmarking suite for understanding *why* AI accelerators are
designed the way they are, by measuring real kernels against the
roofline model instead of just reading about it.

Each kernel is implemented twice (naive PyTorch, and a hand-written
Triton kernel), timed properly, and scored against the theoretical
roofline ceiling for whatever GPU you're running on.

## Why this exists

Every AI chip company's pitch ("10x faster than Nvidia", "3x more
efficient") is a claim about where a workload sits on the roofline
plot. This repo is a first-principles way to check what's actually
achievable, rather than taking a marketing slide at face value.

## Setup (needs a real Nvidia GPU -- Triton doesn't run on Apple Silicon)

**Option A: Modal (recommended, used for this project)**

```bash
pip install modal
modal token new      # links your account/credits via browser
modal run modal_app.py
```

This spins up an A100 on demand, runs the correctness check then the
full benchmark sweep, streams output to your terminal, and tears the
container down when done. You're billed per-second of actual run time,
not for an idle box. Use `modal run modal_app.py --check-only` to skip
the full sweep and just verify a kernel is correct.

**Option B: Colab**, for a quick manual sanity check without setting
up Modal. `Runtime > Change runtime type > T4 GPU` (free tier is
enough for Phase A), then paste in and run the scripts below directly.
Not recommended as the main dev loop, since it's notebook-first and
doesn't integrate with a terminal-driven workflow (Claude Code, etc.)
the way Modal does.

**Option C: any Nvidia GPU box** (rented or local) with CUDA installed.

```bash
pip install -r requirements.txt
```

## Quick start (Options B/C, running directly against a GPU)

```bash
# sanity check that the triton kernel produces correct output
python -m roofline_bench.matmul

# full benchmark sweep across matrix sizes, with roofline analysis
python -m roofline_bench.benchmark
```

## What you'll see

For each matrix size, the harness prints something like:

```
torch_matmul (2048^3)  on  Nvidia A100 40GB
--------------------------------------------------
  arithmetic intensity : 683.20 FLOPs/byte
  ridge point           : 200.64 FLOPs/byte
  regime                : compute-bound
  roofline ceiling      : 312.00 TFLOP/s
  achieved              : 198.40 TFLOP/s
  % of roofline         : 63.6%
  % of peak flops       : 63.6%
```

The interesting number is **% of roofline**. Under ~50% usually means
there's a real inefficiency worth digging into (bad tiling, poor
occupancy, unnecessary memory traffic). Above ~80% and you're close to
what's physically achievable on that chip -- the ceiling isn't the
kernel's fault anymore, it's the hardware's.

## Results dashboard

Pulls all four kernels' sweep results into one comparison table and
one roofline scatter plot. Two steps, since the plot itself needs no
GPU:

```bash
# one-time GPU spend: runs all four sweeps, saves the results as JSON
modal run modal_app.py::save_dashboard_data

# reads that JSON locally, no GPU or Modal needed -- rerun any time
python -m roofline_bench.dashboard
```

Prints the comparison table to the terminal and saves the scatter plot
to `dashboard_output/roofline_scatter.png`. Only rerun the Modal step
when a kernel actually changes; the dashboard script itself is free.

## Roadmap (Phase A -> C)

- [x] matmul: naive torch vs. Triton, with roofline scoring
- [x] softmax: memory-bound, demonstrates why kernel fusion matters
- [x] fused attention: a mini FlashAttention -- Phase A complete
- [x] layer norm / RMSNorm: small, but a good memory-access-pattern case study
- [x] dashboard: pull all kernel results into one comparison view +
      roofline scatter plot

## Notes on the matmul kernel specifically

The Triton kernel in `matmul.py` is intentionally minimal (a single
tiling strategy, no autotuning, no split-K). It will very likely lose
to `torch.matmul` (which calls cuBLAS, a kernel NVIDIA engineers have
tuned for years). That's expected and fine -- the value here isn't
beating cuBLAS on attempt one, it's being able to explain *why* it
loses, in roofline terms, which is a more valuable skill than a fast
kernel with no understanding behind it.

The fixed-config kernel above was running at only ~60% of cuBLAS's
throughput at 1024 and up. Adding `triton.autotune` over `BLOCK_M/N/K`
and `num_warps` closed that gap at 2048/4096 (up to ~55-57% of
roofline), but initially regressed 512/1024 -- traced to the autotune
wrapper's own per-call overhead dominating at those small shapes, not
a bad config choice. The fix bypasses the wrapper below a size
threshold, calling the kernel directly with the original fixed config,
while keeping the autotuned path above it.

## Notes on the softmax kernel specifically

The naive multi-pass version (max, subtract, exp, sum, divide as five
separate torch ops) moves roughly 4x more bytes than the fused Triton
kernel, by construction -- that reduction is guaranteed at every size.
But it only shows up as a wall-clock win at n_cols >= 2048: below
that, our kernel's one-program-per-row launch overhead outweighs the
bytes it saves, so PyTorch's five separately-launched (but
individually well-tuned) ops actually run faster. The crossover point
matches the ~1024 threshold found in the matmul autotune work above.

## Notes on the fused attention kernel specifically

`naive_attention` materializes the full `(seq_len x seq_len)` score
matrix; `triton_attention` fuses QK^T, softmax, and PV into one kernel
using online softmax (running max, running sum, rescaled accumulator),
so that matrix never touches HBM. Arithmetic intensity here scales
linearly with `seq_len` (256/512/1024/2048 FLOPs/byte at
512/1024/2048/4096), unlike softmax's constant intensity -- attention
gets more compute-bound as sequences get longer.

| seq_len | naive_attention | triton_attention | speedup |
|---|---|---|---|
| 512  | 2.3% | 7.3%  | 3.1x |
| 1024 | 6.1% | 28.3% | 4.6x |
| 2048 | 6.5% | 38.0% | 5.8x |
| 4096 | 6.9% | 40.1% | 5.8x |

Triton wins outright at every size tested, including 512 -- no
crossover here.

## Notes on the layer norm kernel specifically

`naive_layernorm` is mean, then variance (needs the mean first), then
normalize + affine (`x_hat * weight + bias`) -- three separate torch
ops, three HBM round trips. `triton_layernorm` loads each row once
(the whole row fits in one block, same convention as softmax.py) and
computes mean, variance, and the normalized+affine output from that
single resident tile: one read, one write, no re-reads. Not Welford's
algorithm -- the simple two-step reduction Triton's own tutorial uses,
which is all you need when the row is already resident rather than
streamed.

One real bug surfaced building this one: the correctness check failed
at 0.0234 against a 0.02 threshold on the first attempt. Traced it to
`naive_layernorm` doing its arithmetic in raw fp16 while
`triton_layernorm` accumulates in fp32 internally -- `torch_matmul`
and `torch_softmax` get fp32 accumulation for free from their own
fused CUDA kernels, but a hand-rolled multi-op reference doesn't.
Fixed by upcasting `naive_layernorm`'s internals to fp32 (matching
what any correct layer norm implementation does), which brought the
diff down to 0.0039 and confirmed it was a precision mismatch between
references, not an algorithm bug.

| n_cols | naive_layernorm | triton_layernorm |
|---|---|---|
| 512  | 2.4% | 14.6% |
| 1024 | 4.9% | 29.2% |
| 2048 | 4.5% | 60.2% |
| 4096 | 4.6% | 77.0% |

Triton wins at every size, same as attention -- no crossover.

## Observed pattern

Four kernels in, the sub-1024/2048 crossover has a clean explanation:
it depends entirely on what the *reference* implementation costs, not
on fusion or this hardware. Matmul and softmax's naive references
(`torch_matmul`, `torch_softmax`) are PyTorch's own fused, single-launch
CUDA kernels -- cheap at every size, including small ones -- so our
kernels' extra per-call/per-launch overhead (the autotune wrapper's
cache lookup, one Triton program per row) loses to them below
~1024-2048 before the fused kernel's real work catches up. Attention
and layer norm's naive references are literal hand-rolled multi-op
decompositions -- `naive_attention` pays real `O(seq_len^2)`
score-matrix traffic, `naive_layernorm` pays three to four separate
kernel launches -- expensive at *every* size, so there's no small-size
regime where the reference is cheap and the fused kernel is
disadvantaged. The crossover isn't about fusion, launch count, or
hardware in general; it's about whether you're benchmarking against a
cheap built-in or an honestly-naive implementation.
