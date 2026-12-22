"""Exact percentiles, Prometheus histogram parsing and histogram quantiles."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

QUANTILES: tuple[tuple[str, float], ...] = (
    ("p50", 0.50),
    ("p90", 0.90),
    ("p95", 0.95),
    ("p99", 0.99),
)


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile of already sorted values.

    Nearest rank always returns an observed sample, so a reported p99 is a
    latency some request actually had rather than an interpolated value.
    """
    if not sorted_values:
        raise ValueError("percentile of an empty sample")
    if not 0.0 < q <= 1.0:
        raise ValueError("q must be in (0, 1]")
    rank = math.ceil(q * len(sorted_values))
    return float(sorted_values[rank - 1])


def summarize_ms(latencies_s: Iterable[float]) -> dict[str, float]:
    """Summarise latencies given in seconds as milliseconds."""
    values = sorted(latencies_s)
    if not values:
        return {"count": 0}
    summary: dict[str, float] = {"count": len(values)}
    for name, q in QUANTILES:
        summary[name] = round(percentile(values, q) * 1000.0, 3)
    summary["max"] = round(values[-1] * 1000.0, 3)
    summary["mean"] = round(math.fsum(values) / len(values) * 1000.0, 3)
    return summary


# Label values may contain braces (route templates such as /api/prices/{symbol}),
# so a quoted value is matched as a unit rather than stopping at the first "}".
_SAMPLE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)"
    r'(?:\{(?P<labels>(?:[^"}]|"(?:[^"\\]|\\.)*")*)\})?'
    r"\s+(?P<value>\S+)(?:\s+\S+)?$"
)
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


@dataclass(frozen=True)
class Histogram:
    """One Prometheus histogram series: cumulative buckets, count and sum."""

    buckets: tuple[tuple[float, float], ...]  # (upper bound, cumulative count)
    count: float
    total: float

    def minus(self, earlier: Histogram) -> Histogram:
        """Observations made between two scrapes of the same series."""
        if [le for le, _ in self.buckets] != [le for le, _ in earlier.buckets]:
            raise ValueError("bucket layouts differ")
        return Histogram(
            buckets=tuple(
                (le, now - before)
                for (le, now), (_, before) in zip(
                    self.buckets, earlier.buckets, strict=True
                )
            ),
            count=self.count - earlier.count,
            total=self.total - earlier.total,
        )


EMPTY_HISTOGRAM = Histogram(buckets=(), count=0.0, total=0.0)


def _parse_value(raw: str) -> float:
    if raw == "+Inf":
        return math.inf
    return float(raw)


def parse_histograms(
    text: str, metric: str
) -> dict[tuple[tuple[str, str], ...], Histogram]:
    """Parse every series of one histogram family from Prometheus text format.

    Series are keyed by their sorted labels, without ``le``.
    """
    buckets: dict[tuple[tuple[str, str], ...], list[tuple[float, float]]] = {}
    counts: dict[tuple[tuple[str, str], ...], float] = {}
    sums: dict[tuple[tuple[str, str], ...], float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE.match(line.strip())
        if match is None:
            continue
        name = match.group("name")
        if name not in (f"{metric}_bucket", f"{metric}_count", f"{metric}_sum"):
            continue
        labels = dict(_LABEL.findall(match.group("labels") or ""))
        le = labels.pop("le", None)
        key = tuple(sorted(labels.items()))
        value = _parse_value(match.group("value"))
        if name.endswith("_bucket"):
            if le is None:
                raise ValueError(f"bucket sample without le: {line}")
            buckets.setdefault(key, []).append((_parse_value(le), value))
        elif name.endswith("_count"):
            counts[key] = value
        else:
            sums[key] = value
    result: dict[tuple[tuple[str, str], ...], Histogram] = {}
    for key, series in buckets.items():
        result[key] = Histogram(
            buckets=tuple(sorted(series)),
            count=counts.get(key, 0.0),
            total=sums.get(key, 0.0),
        )
    return result


def counter_value(text: str, metric: str) -> float | None:
    """Value of an unlabelled counter or gauge sample, or None if absent."""
    for line in text.splitlines():
        match = _SAMPLE.match(line.strip())
        if match and match.group("name") == metric and not match.group("labels"):
            return _parse_value(match.group("value"))
    return None


def histogram_quantile(q: float, histogram: Histogram) -> float | None:
    """Estimate a quantile the way PromQL's ``histogram_quantile`` does.

    Linear interpolation inside the bucket holding the rank. Returns the
    highest finite bound if the rank falls in the ``+Inf`` bucket, and None
    when there are no observations.
    """
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    if not histogram.buckets or histogram.buckets[-1][0] != math.inf:
        raise ValueError("histogram needs a +Inf bucket")
    total = histogram.buckets[-1][1]
    if total <= 0:
        return None
    rank = q * total
    lower_bound, lower_count = 0.0, 0.0
    for upper_bound, cumulative in histogram.buckets:
        if cumulative >= rank:
            if math.isinf(upper_bound):
                return lower_bound
            in_bucket = cumulative - lower_count
            if in_bucket <= 0:
                return upper_bound
            return lower_bound + (upper_bound - lower_bound) * (
                (rank - lower_count) / in_bucket
            )
        lower_bound, lower_count = upper_bound, cumulative
    return lower_bound
