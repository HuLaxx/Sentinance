"""Feature drift and live forecast-performance monitoring for hourly market bars.

Two monitors, both dependency-free (standard library only) so they run inside
the API process and in CI without SciPy:

* ``DriftMonitor`` compares a window of recent bars with a reference window,
  feature by feature, using the Population Stability Index (PSI) on reference
  quantile bins and the two-sample Kolmogorov-Smirnov statistic.

  Market features are autocorrelated (volatility clusters), so the textbook
  i.i.d. cut-offs (PSI 0.25, KS p < 0.01) alarm far too often on windows that
  did not drift. ``DriftMonitor.calibrate`` therefore sets each feature's
  thresholds from a moving-block bootstrap of the reference window: blocks of
  consecutive bars keep the dependence structure, so the thresholds describe
  how much a same-regime window of this length moves by chance.

* ``PerformanceMonitor`` watches a served forecast against the naive
  last-close baseline, one realised bar at a time. It runs a one-sided
  Page-Hinkley test on the scale-free loss differential
  ``(|model error| - |naive error|) / EWMA(|naive error|)`` and reports
  ``degraded`` when the model has become persistently worse than the baseline
  it was promoted over. That is the signal a registry rollback acts on.

Nothing here is a trading signal.
"""

from __future__ import annotations

import bisect
import itertools
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

FEATURES = ("log_return", "abs_log_return", "log_volume", "log_range")
STATUS_ORDER = ("ok", "warn", "drift")
PSI_EPSILON = 1e-4
MAX_WINDOW = 100_000


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------


def validate_bars(bars: Sequence[Mapping[str, Any]]) -> None:
    """Reject bars a monitor must not silently score."""
    if len(bars) < 2:
        raise ValueError("Need at least two bars")
    if len(bars) > MAX_WINDOW:
        raise ValueError("Window exceeds the supported size")
    previous: float | None = None
    for bar in bars:
        try:
            timestamp = float(bar["timestamp"])
            prices = [float(bar[key]) for key in ("open", "high", "low", "close")]
            volume = float(bar["volume"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Bar is missing a numeric OHLCV field") from exc
        values = [timestamp, volume, *prices]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Bar has a non-finite value")
        if min(prices) <= 0 or volume < 0:
            raise ValueError("Bar has a non-positive price or negative volume")
        high, low = prices[1], prices[2]
        if high < low or not low <= prices[0] <= high or not low <= prices[3] <= high:
            raise ValueError("Bar violates low <= open, close <= high")
        if previous is not None and timestamp <= previous:
            raise ValueError("Bars must be strictly increasing in time")
        previous = timestamp


def bar_features(bars: Sequence[Mapping[str, Any]]) -> dict[str, list[float]]:
    """Per-bar features aligned to ``bars[1:]`` (the first bar has no return)."""
    validate_bars(bars)
    out: dict[str, list[float]] = {name: [] for name in FEATURES}
    for prev, bar in itertools.pairwise(bars):
        log_return = math.log(float(bar["close"]) / float(prev["close"]))
        out["log_return"].append(log_return)
        out["abs_log_return"].append(abs(log_return))
        out["log_volume"].append(math.log1p(float(bar["volume"])))
        out["log_range"].append(math.log(float(bar["high"]) / float(bar["low"])))
    return out


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile (NumPy's default) of sorted values."""
    if not sorted_values:
        raise ValueError("Quantile of an empty sample")
    position = q * (len(sorted_values) - 1)
    low = math.floor(position)
    high = min(low + 1, len(sorted_values) - 1)
    weight = position - low
    return sorted_values[low] * (1 - weight) + sorted_values[high] * weight


def quantile_edges(reference: Sequence[float], bins: int) -> list[float]:
    """Interior bin edges at reference quantiles; ties collapse duplicate edges."""
    if bins < 2:
        raise ValueError("PSI needs at least two bins")
    ordered = sorted(reference)
    edges: list[float] = []
    for k in range(1, bins):
        edge = _quantile(ordered, k / bins)
        if not edges or edge > edges[-1]:
            edges.append(edge)
    return edges


def _bin_shares(values: Sequence[float], edges: Sequence[float]) -> list[float]:
    # Right-closed bins (e_{k-1}, e_k]: with heavily tied references (a frozen
    # feed's zeros) the tied mass stays in its own bin instead of absorbing
    # every larger value.
    counts = [0] * (len(edges) + 1)
    for value in values:
        counts[bisect.bisect_left(edges, value)] += 1
    return [max(count / len(values), PSI_EPSILON) for count in counts]


def psi(reference: Sequence[float], current: Sequence[float], bins: int = 10) -> float:
    """Population Stability Index of ``current`` against ``reference``."""
    if not reference or not current:
        raise ValueError("PSI of an empty sample")
    edges = quantile_edges(reference, bins)
    expected = _bin_shares(reference, edges)
    actual = _bin_shares(current, edges)
    return math.fsum(
        (a - e) * math.log(a / e) for a, e in zip(actual, expected, strict=True)
    )


def ks_statistic(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sample Kolmogorov-Smirnov D: the largest gap between the two ECDFs."""
    if not a or not b:
        raise ValueError("KS of an empty sample")
    xs, ys = sorted(a), sorted(b)
    n, m = len(xs), len(ys)
    i = j = 0
    d = 0.0
    while i < n and j < m:
        value = min(xs[i], ys[j])
        while i < n and xs[i] <= value:
            i += 1
        while j < m and ys[j] <= value:
            j += 1
        d = max(d, abs(i / n - j / m))
    return d


def kolmogorov_sf(x: float) -> float:
    """Survival function of the Kolmogorov distribution, P(K > x)."""
    if x < 0.2:  # the series converges slowly there and the value is 1 - 1e-6 or more
        return 1.0
    total = 0.0
    for k in range(1, 101):
        term = math.exp(-2.0 * k * k * x * x)
        total += term if k % 2 else -term
        if term < 1e-16:
            break
    return min(1.0, max(0.0, 2.0 * total))


def ks_pvalue(d: float, n: int, m: int) -> float:
    """Asymptotic two-sided p-value for D under an i.i.d. null."""
    effective = n * m / (n + m)
    return kolmogorov_sf(math.sqrt(effective) * d)


# ---------------------------------------------------------------------------
# Feature drift
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureThresholds:
    """Per-feature alarm levels; ``warn`` below ``drift`` for both statistics."""

    psi_warn: float
    psi_drift: float
    ks_warn: float
    ks_drift: float

    def __post_init__(self) -> None:
        values = (self.psi_warn, self.psi_drift, self.ks_warn, self.ks_drift)
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("Thresholds must be finite and positive")
        if self.psi_warn > self.psi_drift or self.ks_warn > self.ks_drift:
            raise ValueError("Warn thresholds must not exceed drift thresholds")


# Industry rule of thumb (PSI 0.1 / 0.25) and a KS D equivalent to p < 0.05 /
# p < 0.01 for the given window; used only when no calibration is supplied.
def textbook_thresholds(reference_size: int, window: int) -> FeatureThresholds:
    effective = reference_size * window / (reference_size + window)
    return FeatureThresholds(
        psi_warn=0.10,
        psi_drift=0.25,
        ks_warn=1.358 / math.sqrt(effective),
        ks_drift=1.628 / math.sqrt(effective),
    )


@dataclass
class FeatureDrift:
    feature: str
    psi: float
    ks_d: float
    ks_pvalue_iid: float
    status: str


@dataclass
class DriftReport:
    status: str
    window_bars: int
    reference_bars: int
    features: list[FeatureDrift] = field(default_factory=list)
    drifted_features: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _status(value: float, warn: float, drift: float) -> str:
    return "drift" if value > drift else "warn" if value > warn else "ok"


def _worst(statuses: Sequence[str]) -> str:
    return max(statuses, key=STATUS_ORDER.index) if statuses else "ok"


def moving_block_bootstrap(
    rows: Sequence[Sequence[float]], length: int, block: int, rng: random.Random
) -> list[Sequence[float]]:
    """Concatenate random runs of ``block`` consecutive rows up to ``length``."""
    if not 1 <= block <= len(rows):
        raise ValueError("Block length must be between 1 and the number of rows")
    sample: list[Sequence[float]] = []
    while len(sample) < length:
        start = rng.randrange(len(rows) - block + 1)
        sample.extend(rows[start : start + block])
    return sample[:length]


class DriftMonitor:
    """Score a window of bars against a fixed reference window of bars."""

    def __init__(
        self,
        reference_bars: Sequence[Mapping[str, Any]],
        *,
        window: int,
        bins: int = 10,
        thresholds: Mapping[str, FeatureThresholds] | None = None,
    ) -> None:
        self.reference = bar_features(reference_bars)
        self.reference_size = len(self.reference[FEATURES[0]])
        if window < 10:
            raise ValueError("Drift window must cover at least 10 bars")
        if self.reference_size < 2 * window:
            raise ValueError("Reference must hold at least two windows of bars")
        self.window = window
        self.bins = bins
        default = textbook_thresholds(self.reference_size, window)
        self.thresholds = {name: default for name in FEATURES}
        if thresholds is not None:
            missing = set(FEATURES) - set(thresholds)
            if missing:
                raise ValueError(f"Thresholds missing for {sorted(missing)}")
            self.thresholds = {name: thresholds[name] for name in FEATURES}

    @classmethod
    def calibrate(
        cls,
        reference_bars: Sequence[Mapping[str, Any]],
        *,
        window: int,
        bins: int = 10,
        block: int = 24,
        resamples: int = 400,
        warn_quantile: float = 0.95,
        drift_quantile: float = 0.995,
        seed: int = 0,
    ) -> DriftMonitor:
        """Set thresholds from a moving-block bootstrap of the reference itself."""
        if not 0.5 <= warn_quantile <= drift_quantile < 1:
            raise ValueError("Require 0.5 <= warn_quantile <= drift_quantile < 1")
        if resamples < 50:
            raise ValueError("Need at least 50 bootstrap resamples")
        monitor = cls(reference_bars, window=window, bins=bins)
        rows = list(zip(*(monitor.reference[name] for name in FEATURES), strict=True))
        rng = random.Random(seed)
        psis: dict[str, list[float]] = {name: [] for name in FEATURES}
        kss: dict[str, list[float]] = {name: [] for name in FEATURES}
        for _ in range(resamples):
            sample = moving_block_bootstrap(rows, window, block, rng)
            for index, name in enumerate(FEATURES):
                values = [row[index] for row in sample]
                psis[name].append(psi(monitor.reference[name], values, bins))
                kss[name].append(ks_statistic(monitor.reference[name], values))
        thresholds = {}
        for name in FEATURES:
            p, k = sorted(psis[name]), sorted(kss[name])
            thresholds[name] = FeatureThresholds(
                psi_warn=_quantile(p, warn_quantile),
                psi_drift=_quantile(p, drift_quantile),
                ks_warn=_quantile(k, warn_quantile),
                ks_drift=_quantile(k, drift_quantile),
            )
        monitor.thresholds = thresholds
        return monitor

    def assess(self, window_bars: Sequence[Mapping[str, Any]]) -> DriftReport:
        return self.assess_features(bar_features(window_bars))

    def assess_features(self, current: Mapping[str, Sequence[float]]) -> DriftReport:
        if set(current) != set(FEATURES):
            raise ValueError("Window features do not match the monitored features")
        sizes = {len(current[name]) for name in FEATURES}
        if len(sizes) != 1:
            raise ValueError("Window features have different lengths")
        if not all(math.isfinite(v) for name in FEATURES for v in current[name]):
            raise ValueError("Window features must be finite")
        size = sizes.pop()
        if size < 10:
            raise ValueError("Window must cover at least 10 bars")
        results = []
        for name in FEATURES:
            limits = self.thresholds[name]
            value_psi = psi(self.reference[name], current[name], self.bins)
            value_ks = ks_statistic(self.reference[name], current[name])
            status = _worst(
                [
                    _status(value_psi, limits.psi_warn, limits.psi_drift),
                    _status(value_ks, limits.ks_warn, limits.ks_drift),
                ]
            )
            results.append(
                FeatureDrift(
                    feature=name,
                    psi=value_psi,
                    ks_d=value_ks,
                    ks_pvalue_iid=ks_pvalue(value_ks, self.reference_size, size),
                    status=status,
                )
            )
        return DriftReport(
            status=_worst([r.status for r in results]),
            window_bars=size,
            reference_bars=self.reference_size,
            features=results,
            drifted_features=[r.feature for r in results if r.status == "drift"],
        )

    def thresholds_dict(self) -> dict[str, dict[str, float]]:
        return {name: asdict(self.thresholds[name]) for name in FEATURES}


# ---------------------------------------------------------------------------
# Live forecast performance
# ---------------------------------------------------------------------------


@dataclass
class PerformanceStatus:
    status: str
    observations: int
    rolling_skill: float | None
    page_hinkley: float
    alarm_at: int | None


class PerformanceMonitor:
    """One-sided Page-Hinkley test on the model-minus-naive loss differential.

    ``delta`` is the tolerated mean excess (in units of typical naive error)
    before evidence accumulates; ``threshold`` is how much accumulated excess
    raises the alarm. ``warmup`` realised bars seed the error scale first.
    """

    def __init__(
        self,
        *,
        delta: float = 0.10,
        threshold: float = 12.0,
        warmup: int = 24,
        scale_half_life: float = 48.0,
        clip: float = 5.0,
        skill_window: int = 72,
    ) -> None:
        if not (delta >= 0 and threshold > 0 and warmup >= 1 and clip > 0):
            raise ValueError("Invalid Page-Hinkley configuration")
        if scale_half_life <= 0 or skill_window < 2:
            raise ValueError("Invalid scale or skill window")
        self.delta = delta
        self.threshold = threshold
        self.warmup = warmup
        self.clip = clip
        self.alpha = 1.0 - 0.5 ** (1.0 / scale_half_life)
        self.skill_window = skill_window
        self.observations = 0
        self.scale: float | None = None
        self._warm: list[float] = []
        self.cumulative = 0.0
        self.minimum = 0.0
        self.alarm_at: int | None = None
        self._recent: list[tuple[float, float]] = []

    def update(self, actual: float, model: float, naive: float) -> bool:
        """Feed one realised bar; return True on the bar that raises the alarm."""
        values = (actual, model, naive)
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("Prices must be finite and positive")
        model_error = abs(model - actual) / actual
        naive_error = abs(naive - actual) / actual
        self.observations += 1
        self._recent.append((model_error, naive_error))
        if len(self._recent) > self.skill_window:
            self._recent.pop(0)
        if self.scale is None:
            self._warm.append(naive_error)
            if len(self._warm) >= self.warmup:
                self.scale = max(math.fsum(self._warm) / len(self._warm), 1e-9)
            return False
        score = (model_error - naive_error) / self.scale
        score = max(-self.clip, min(self.clip, score))
        self.scale = max((1 - self.alpha) * self.scale + self.alpha * naive_error, 1e-9)
        self.cumulative += score - self.delta
        self.minimum = min(self.minimum, self.cumulative)
        if self.alarm_at is None and self.cumulative - self.minimum > self.threshold:
            self.alarm_at = self.observations
            return True
        return False

    def status(self) -> PerformanceStatus:
        skill = None
        if self._recent:
            model = math.fsum(m for m, _ in self._recent)
            naive = math.fsum(n for _, n in self._recent)
            skill = 1.0 - model / naive if naive > 0 else None
        return PerformanceStatus(
            status="degraded" if self.alarm_at is not None else "ok",
            observations=self.observations,
            rolling_skill=skill,
            page_hinkley=self.cumulative - self.minimum,
            alarm_at=self.alarm_at,
        )
