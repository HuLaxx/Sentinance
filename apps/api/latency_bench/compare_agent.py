"""In-process A/B timing of the forecast-evidence workflow: base vs this change.

CI passes the pull request's base version of ``evidence_agent.py``; both
versions answer the same pinned synthetic report in one process, alternating,
so runner noise hits both equally. Outputs must match apart from timings.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import evidence_agent

TIMING_KEYS = ("latency_ms",)


def load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def without_timings(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: without_timings(v) for k, v in value.items() if k not in TIMING_KEYS}
    if isinstance(value, list):
        return [without_timings(v) for v in value]
    return value


def time_calls(fn: Any, n: int) -> list[float]:
    out = []
    for _ in range(n):
        start = time.perf_counter()
        fn()
        out.append((time.perf_counter() - start) * 1000.0)
    return out


def summary(ms: list[float]) -> dict[str, float]:
    ordered = sorted(ms)
    return {
        "median_ms": round(statistics.median(ordered), 3),
        "p99_ms": round(ordered[max(0, round(0.99 * len(ordered)) - 1)], 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--calls", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    pinned = json.loads(args.manifest.read_text())["forecast_report"]
    path, digest = Path(pinned["path"]), pinned["sha256"]
    base = load_module(args.baseline, "evidence_agent_base")
    candidates = {
        "base": base.run_evidence_agent,
        "head": evidence_agent.run_evidence_agent,
    }

    outputs = {
        name: fn("compare forecasts", path, digest) for name, fn in candidates.items()
    }
    same = without_timings(outputs["base"]) == without_timings(outputs["head"])
    samples: dict[str, list[float]] = {name: [] for name in candidates}
    for _ in range(args.rounds):  # alternate so drift affects both
        for name, fn in candidates.items():
            samples[name] += time_calls(
                lambda fn=fn: fn("compare forecasts", path, digest), args.calls
            )
    result = {
        "synthetic": True,
        "report_rows": pinned["test_rows"],
        "calls_each": args.rounds * args.calls,
        "identical_output": same,
        "base": summary(samples["base"]),
        "head": summary(samples["head"]),
    }
    result["speedup_median"] = round(
        result["base"]["median_ms"] / result["head"]["median_ms"], 2
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
