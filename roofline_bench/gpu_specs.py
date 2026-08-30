"""
Peak FLOPs and memory bandwidth for common GPUs, used to compute
where a kernel lands on the roofline plot.

Numbers are the manufacturer-quoted peaks (not achievable in practice,
which is exactly the point: your measured performance vs. this peak
tells you how much headroom is left).

FLOPs are for the dtype that dominates LLM inference workloads today.
Add entries here as you test on different hardware (Modal A100/H100,
a rented box, etc.) -- run `nvidia-smi --query-gpu=name --format=csv`
to see which GPU you actually have.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class GPUSpec:
    name: str
    peak_flops_fp16: float   # FLOPs/sec, dense (no sparsity), tensor cores
    peak_flops_fp8: float    # FLOPs/sec, where supported (0 if unsupported)
    mem_bandwidth: float     # bytes/sec, HBM
    sram_bytes: int          # on-chip SRAM/L2 cache, bytes (rough)

    @property
    def ridge_point_fp16(self) -> float:
        """Arithmetic intensity (FLOPs/byte) at which FP16 compute
        and memory bandwidth are equally limiting. Below this,
        you're memory-bound; above it, you're compute-bound."""
        return self.peak_flops_fp16 / self.mem_bandwidth


# Modal's on-demand GPUs -- these are the two you'll actually be
# benchmarking on for Phase A.
GPUS = {
    "t4": GPUSpec(
        name="Nvidia T4",
        peak_flops_fp16=65e12,
        peak_flops_fp8=0,  # no native FP8 support
        mem_bandwidth=320e9,
        sram_bytes=4 * 1024 * 1024,  # ~4MB L2
    ),
    "a100_40gb": GPUSpec(
        name="Nvidia A100 40GB",
        peak_flops_fp16=312e12,
        peak_flops_fp8=0,  # no native FP8 support (Hopper+ only)
        mem_bandwidth=1.555e12,
        sram_bytes=40 * 1024 * 1024,  # ~40MB L2
    ),
    "h100_sxm": GPUSpec(
        name="Nvidia H100 SXM",
        peak_flops_fp16=989e12,
        peak_flops_fp8=1979e12,
        mem_bandwidth=3.35e12,
        sram_bytes=50 * 1024 * 1024,  # ~50MB L2
    ),
}


def detect_gpu() -> str:
    """Best-effort match of the current GPU to a key in GPUS.
    Falls back to prompting the user to pick manually."""
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU detected.")
        name = torch.cuda.get_device_name(0).lower()
        if "t4" in name:
            return "t4"
        if "a100" in name:
            return "a100_40gb"
        if "h100" in name:
            return "h100_sxm"
        raise RuntimeError(
            f"GPU '{name}' isn't in gpu_specs.GPUS yet -- add an entry "
            f"for it (check techpowerup.com for the spec sheet)."
        )
    except ImportError:
        raise RuntimeError("torch isn't installed -- run pip install -r requirements.txt")
