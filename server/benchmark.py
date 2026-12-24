"""Throughput benchmark for batched standard-unit arrays.

Measures ticks/sec for an array of N units ticking together, and
unit-ticks/sec (= N * ticks/sec), at the large-profile scale classes
P-M (64 units) and P-L (1,024 units) by default.

Two parameter sets:
  example : bundled params/example.dcp (627 active connections/unit)
  dense   : synthetic worst case, all 8,192 connections/unit active

Honesty notes: this measures the machine it runs on.  In the
development environment there is no GPU and no PyTorch, so results
there are CPU/NumPy only and must not be quoted as GPU numbers.
Joules are not measured.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model import Parameters, encode_weight  # noqa: E402

try:
    from .batch import UnitArray
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from batch import UnitArray  # type: ignore


def dense_parameters() -> Parameters:
    """Synthetic parameters with every connection active."""
    rng = np.random.default_rng(1234)
    sources = rng.integers(0, 256, size=(256, 32)).tolist()
    weights = [
        [
            encode_weight(int(rng.integers(0, 16)), int(rng.integers(1, 8)),
                          int(rng.integers(0, 2)))
            for _ in range(32)
        ]
        for _ in range(256)
    ]
    example = Parameters.load(
        Path(__file__).resolve().parent.parent / "params" / "example.dcp"
    )
    return Parameters(
        sources=sources,
        weights=weights,
        input_map=example.input_map,
        output_map=example.output_map,
        gain_shift=example.gain_shift,
    )


def benchmark_one(params: Parameters, units: int, backend: str,
                  device, budget_seconds: float) -> dict:
    array = UnitArray(params, num_units=units, backend=backend, device=device)
    rng = np.random.default_rng(42)
    inputs = rng.integers(0, 64, size=(units, 32)).astype(np.uint8)
    inputs = np.where(inputs & 0b11, inputs, 0).astype(np.uint8)
    state = rng.integers(0, 64, size=(units, 256)).astype(np.uint8)
    state = np.where(state & 0b11, state, 0).astype(np.uint8)
    array.reset(state)

    def sync():
        if array.backend == "torch" and array.device.startswith("cuda"):
            array._torch.cuda.synchronize()

    for _ in range(3):  # warmup
        array.step(inputs, return_outputs=False)
    sync()
    ticks = 0
    start = time.perf_counter()
    while True:
        batch = 10
        for _ in range(batch):
            array.step(inputs, return_outputs=False)
        ticks += batch
        sync()
        elapsed = time.perf_counter() - start
        if elapsed >= budget_seconds:
            break
    return {
        "units": units,
        "backend": array.backend,
        "device": array.device,
        "active_connections_per_unit": array.active_connections_per_unit,
        "ticks": ticks,
        "seconds": round(elapsed, 4),
        "ticks_per_second": round(ticks / elapsed, 2),
        "unit_ticks_per_second": round(units * ticks / elapsed, 1),
        "ms_per_array_tick": round(1000.0 * elapsed / ticks, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--units", type=int, nargs="+", default=[64, 1024])
    parser.add_argument("--backend", default="auto", choices=["auto", "numpy", "torch"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--seconds", type=float, default=2.0,
                        help="time budget per configuration")
    parser.add_argument("--output", default=None, help="write JSON results here")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    parameter_sets = {
        "example": Parameters.load(root / "params" / "example.dcp"),
        "dense_synthetic": dense_parameters(),
    }
    try:
        import torch

        torch_info = {"installed": True, "version": torch.__version__,
                      "cuda_available": bool(torch.cuda.is_available())}
    except ImportError:
        torch_info = {"installed": False, "cuda_available": False}

    results = {
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch_info,
            "note": "CPU/NumPy numbers unless backend/device say otherwise; "
                    "no GPU measurement unless device is cuda; joules not measured",
        },
        "results": {},
    }
    for name, params in parameter_sets.items():
        results["results"][name] = []
        for units in args.units:
            row = benchmark_one(params, units, args.backend, args.device, args.seconds)
            results["results"][name].append(row)
            print(
                f"{name:16s} units={units:5d} backend={row['backend']}/{row['device']} "
                f"active_conn/unit={row['active_connections_per_unit']:5d} "
                f"{row['ticks_per_second']:10.2f} ticks/s  "
                f"{row['unit_ticks_per_second']:12.1f} unit-ticks/s  "
                f"({row['ms_per_array_tick']:.3f} ms/array-tick)"
            )
    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2) + "\n")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
