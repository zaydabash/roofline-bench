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

## Roadmap (Phase A -> C)

- [x] matmul: naive torch vs. Triton, with roofline scoring
- [ ] softmax (in progress): memory-bound, demonstrates why kernel fusion matters
- [ ] fused attention: a mini FlashAttention, the big one
- [ ] layer norm / RMSNorm: small, but a good memory-access-pattern case study
- [ ] dashboard: pull all kernel results into one comparison view +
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
