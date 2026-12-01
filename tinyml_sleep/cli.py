"""Run the trace-driven TinyML sleep scheduling baseline."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from .core import (
    BurstGate,
    EnergyProfile,
    RollingQuantileForecaster,
    load_trace,
    simulate,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", help="CSV file with timestamp and optional byte counts")
    parser.add_argument("--quantile", type=float, default=0.1)
    parser.add_argument("--window", type=int, default=64)
    parser.add_argument("--burst-threshold", type=float, default=0.05, help="seconds")
    parser.add_argument("--inference-energy", type=float, default=0.001, help="joules")
    args = parser.parse_args()

    profile = EnergyProfile(inference_j=args.inference_energy)
    result = simulate(
        load_trace(args.trace),
        RollingQuantileForecaster(args.quantile, args.window),
        profile,
        BurstGate(args.burst_threshold),
    )
    print(json.dumps(asdict(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
