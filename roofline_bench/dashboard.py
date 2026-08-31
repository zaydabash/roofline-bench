"""
Phase A results dashboard: pulls the matmul, softmax, and attention
sweep results into one comparison table and one roofline scatter plot.

Doesn't run any kernels itself -- reads the JSON file produced by
`modal run modal_app.py::save_dashboard_data` (see that function's
docstring). This script needs no GPU and no Modal; it just needs
matplotlib, which is a local plotting dependency, not something the
Modal image needs.

Usage:
    modal run modal_app.py::save_dashboard_data   # one-time GPU spend
    python -m roofline_bench.dashboard             # reads the JSON, plots locally
"""

import json
import os
import sys

import matplotlib.pyplot as plt

from roofline_bench.gpu_specs import GPUS

DEFAULT_RESULTS_PATH = "benchmark_results.json"
DEFAULT_PLOT_PATH = "dashboard_output/roofline_scatter.png"

# One color per kernel family, one marker per implementation, so the
# scatter reads at a glance: color = which kernel, shape = naive/fused
# vs the reference.
FAMILY_COLORS = {
    "matmul": "tab:blue", "softmax": "tab:orange",
    "attention": "tab:green", "layernorm": "tab:red",
}


def _kernel_family(name: str) -> str:
    for family in FAMILY_COLORS:
        if family in name:
            return family
    return "other"


def _is_triton(name: str) -> bool:
    return name.startswith("triton_")


def load_results(path: str = DEFAULT_RESULTS_PATH) -> list[dict]:
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"No results file at {path!r}. Generate it first:\n"
              f"    modal run modal_app.py::save_dashboard_data", file=sys.stderr)
        raise


def print_summary_table(results: list[dict]) -> None:
    header = f"{'kernel':<32} {'regime':<14} {'% of roofline':>14}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['kernel']:<32} {r['regime']:<14} {r['pct_of_roofline']:>13.1f}%")


def plot_roofline(results: list[dict], out_path: str = DEFAULT_PLOT_PATH) -> None:
    gpu_name = results[0]["gpu"]
    gpu = next(g for g in GPUS.values() if g.name == gpu_name)

    fig, ax = plt.subplots(figsize=(9, 6))

    ai_values = [r["arithmetic_intensity"] for r in results]
    ridge = gpu.peak_flops_fp16 / gpu.mem_bandwidth
    ai_lo = min(ai_values + [ridge]) / 4
    ai_hi = max(ai_values + [ridge]) * 4

    # The roofline itself: a diagonal (bandwidth-bound) line up to the
    # ridge point, then a flat line (compute-bound) after it.
    ax.plot([ai_lo, ridge], [ai_lo * gpu.mem_bandwidth / 1e12, gpu.peak_flops_fp16 / 1e12],
            color="black", linewidth=1.5)
    ax.plot([ridge, ai_hi], [gpu.peak_flops_fp16 / 1e12, gpu.peak_flops_fp16 / 1e12],
            color="black", linewidth=1.5)

    for r in results:
        family = _kernel_family(r["kernel"])
        ax.scatter(
            r["arithmetic_intensity"], r["achieved_flops"] / 1e12,
            color=FAMILY_COLORS.get(family, "tab:gray"),
            marker="o" if _is_triton(r["kernel"]) else "x",
            s=70,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOPs/byte)")
    ax.set_ylabel("Achieved performance (TFLOP/s)")
    ax.set_title(f"Phase A roofline: measured kernels vs. {gpu_name}")

    # Legend: one entry per kernel family (color), one for triton vs.
    # reference (marker shape), one for the roofline line itself --
    # built manually since the scatter/line calls above don't carry
    # per-call labels.
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=color, markersize=9, label=family)
        for family, color in FAMILY_COLORS.items()
    ] + [
        plt.Line2D([0], [0], marker="o", color="gray", linestyle="", markersize=9, label="triton (fused)"),
        plt.Line2D([0], [0], marker="x", color="gray", linestyle="", markersize=9, label="reference (naive/torch)"),
        plt.Line2D([0], [0], color="black", linewidth=1.5, label=f"{gpu_name} roofline"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=9)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    results = load_results()
    print_summary_table(results)
    print()
    plot_roofline(results)
