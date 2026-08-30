"""
The actual roofline math. Given how many FLOPs an operation performs,
how many bytes it moves, and how long it took, this tells you:

  1. arithmetic intensity  (FLOPs / byte)  -- a property of the OPERATION
  2. achieved performance   (FLOPs / sec)   -- a property of your KERNEL
  3. whether you're memory-bound or compute-bound on THIS gpu
  4. what fraction of the relevant peak you actually hit

This is the module that turns a stopwatch number into the kind of
statement a chip company's benchmark slide is making (and lets you
check whether their slide is honest).
"""

from dataclasses import dataclass
from roofline_bench.gpu_specs import GPUSpec


@dataclass
class KernelMeasurement:
    name: str
    flops: float          # total floating point ops performed
    bytes_moved: float    # total bytes read + written from/to HBM
    seconds: float        # measured wall-clock time

    @property
    def arithmetic_intensity(self) -> float:
        return self.flops / self.bytes_moved

    @property
    def achieved_flops_per_sec(self) -> float:
        return self.flops / self.seconds


def analyze(measurement: KernelMeasurement, gpu: GPUSpec, dtype: str = "fp16") -> dict:
    """Classify a measured kernel against a GPU's roofline."""
    peak_flops = gpu.peak_flops_fp8 if dtype == "fp8" else gpu.peak_flops_fp16
    if peak_flops == 0:
        raise ValueError(f"{gpu.name} has no peak FLOPs recorded for dtype={dtype}")

    ai = measurement.arithmetic_intensity
    ridge = peak_flops / gpu.mem_bandwidth

    # The roofline ceiling at this specific arithmetic intensity:
    # either you're bandwidth-limited (the diagonal) or you're
    # compute-limited (the flat roof), whichever is lower.
    memory_bound_ceiling = ai * gpu.mem_bandwidth
    roofline_ceiling = min(memory_bound_ceiling, peak_flops)

    achieved = measurement.achieved_flops_per_sec
    regime = "memory-bound" if ai < ridge else "compute-bound"

    return {
        "kernel": measurement.name,
        "gpu": gpu.name,
        "arithmetic_intensity": ai,
        "ridge_point": ridge,
        "regime": regime,
        "roofline_ceiling_flops": roofline_ceiling,
        "achieved_flops": achieved,
        "pct_of_roofline": 100 * achieved / roofline_ceiling,
        "pct_of_peak_flops": 100 * achieved / peak_flops,
    }


def print_report(result: dict) -> None:
    print(f"\n{result['kernel']}  on  {result['gpu']}")
    print("-" * 50)
    print(f"  arithmetic intensity : {result['arithmetic_intensity']:.2f} FLOPs/byte")
    print(f"  ridge point          : {result['ridge_point']:.2f} FLOPs/byte")
    print(f"  regime               : {result['regime']}")
    print(f"  roofline ceiling     : {result['roofline_ceiling_flops']/1e12:.2f} TFLOP/s")
    print(f"  achieved             : {result['achieved_flops']/1e12:.2f} TFLOP/s")
    print(f"  % of roofline        : {result['pct_of_roofline']:.1f}%")
    print(f"  % of peak flops      : {result['pct_of_peak_flops']:.1f}%")
