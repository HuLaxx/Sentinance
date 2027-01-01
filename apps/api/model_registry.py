"""Staged forecast-model registry with a promotion gate and a tamper-evident audit log.

Built on the content-addressed store in ``experiment_registry``: a model
version *is* the SHA-256 of its canonical evaluation report, so the metrics a
promotion decision used cannot change after the fact.

Lifecycle: ``candidate -> production -> archived``. Promotion runs a gate:

1. the report is complete, its metrics are finite and the test window is long
   enough to mean something;
2. the model is shown to be non-inferior to the best baseline on the same test
   rows: a Diebold-Mariano style one-sided test with a Newey-West variance on
   the per-row absolute-error differences, against a relative MAE margin;
3. if a production model exists, the challenger was scored on the *same* data
   (source, symbol, evaluation and test window). Reports on different windows
   are incomparable, and the gate refuses rather than compare them; then the
   challenger must be non-inferior to the champion by the same test;
4. promotion is refused while the live drift monitor reports ``drift``.

Every registration, gate decision, promotion and rollback appends one JSON
line to ``audit.jsonl``. Each line carries the SHA-256 of the previous line,
so editing or deleting history breaks ``verify()``, which also replays the log
and checks it reproduces the current stage of every version.

State changes are serialised with ``fcntl.flock`` and published with an
atomic ``os.replace``, so two processes cannot interleave a promotion.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from experiment_registry import read_report, register_report

STAGES = ("candidate", "production", "archived")
GENESIS = "0" * 64
ACTOR_MAX = 64


@dataclass(frozen=True)
class PromotionPolicy:
    model_key: str = "ridge_ar1"
    baseline_keys: tuple[str, ...] = ("last_close",)
    min_test_rows: int = 100
    # Non-inferiority: the challenger's mean absolute error may exceed the
    # comparator's by at most this fraction, shown at the given one-sided level.
    margin_vs_baseline: float = 0.01
    margin_vs_champion: float = 0.01
    significance: float = 0.05
    block_on_drift: bool = True

    def __post_init__(self) -> None:
        if not 0 < self.significance < 0.5:
            raise ValueError("Significance must be in (0, 0.5)")
        if self.margin_vs_baseline < 0 or self.margin_vs_champion < 0:
            raise ValueError("Margins must not be negative")
        if not self.baseline_keys or self.min_test_rows < 10:
            raise ValueError("Need at least one baseline and ten test rows")


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def newey_west_lag(n: int) -> int:
    """Automatic HAC bandwidth, floor(4 (n / 100) ** (2 / 9))."""
    return math.floor(4 * (n / 100) ** (2 / 9))


def non_inferiority(
    challenger_loss: list[float], comparator_loss: list[float], margin: float
) -> dict[str, float | int]:
    """Diebold-Mariano style test of H0: mean(challenger - comparator) >= margin * mean(comparator).

    Loss differentials of one-step forecasts are autocorrelated, so the
    variance of their mean uses a Newey-West (Bartlett kernel) estimate.
    A small one-sided p-value means the challenger is shown to be no worse
    than the comparator by more than ``margin`` (as a fraction of its MAE).
    """
    n = len(challenger_loss)
    if n != len(comparator_loss) or n < 10:
        raise ValueError("Need two aligned loss series of at least ten rows")
    d = [c - b for c, b in zip(challenger_loss, comparator_loss, strict=True)]
    mean_d = math.fsum(d) / n
    comparator_mae = math.fsum(comparator_loss) / n
    centred = [x - mean_d for x in d]
    lag = min(newey_west_lag(n), n - 1)
    variance = math.fsum(x * x for x in centred) / n
    for k in range(1, lag + 1):
        gamma = math.fsum(centred[t] * centred[t - k] for t in range(k, n)) / n
        variance += 2 * (1 - k / (lag + 1)) * gamma
    se = math.sqrt(max(variance, 0.0) / n)
    shifted = mean_d - margin * comparator_mae
    if se == 0:
        z = -math.inf if shifted < 0 else math.inf if shifted > 0 else 0.0
    else:
        z = shifted / se
    p_value = _normal_cdf(z) if math.isfinite(z) else (0.0 if z < 0 else 1.0)
    return {
        "rows": n,
        "hac_lag": lag,
        "mean_loss_difference": mean_d,
        "relative_mae_difference": mean_d / comparator_mae if comparator_mae else 0.0,
        "z": z if math.isfinite(z) else (-1e9 if z < 0 else 1e9),
        "p_value": p_value,
    }


def _losses(report: dict[str, Any], key: str) -> dict[str, float]:
    """Absolute error per target timestamp for one forecaster in a report."""
    losses: dict[str, float] = {}
    for row in report["predictions"]:
        target, actual, value = row["target_utc"], row["actual"], row[key]
        for number in (actual, value):
            if isinstance(number, bool) or not isinstance(number, int | float):
                raise TypeError(f"{key} prediction is not numeric")
            if not math.isfinite(number):
                raise ValueError(f"{key} prediction is not finite")
        if target in losses:
            raise ValueError("Duplicate prediction target")
        losses[str(target)] = abs(float(value) - float(actual))
    return losses


@dataclass
class GateDecision:
    approved: bool
    version: str
    champion: str | None
    checks: list[dict[str, Any]] = field(default_factory=list)
    statistics: dict[str, Any] = field(default_factory=dict)

    @property
    def reasons(self) -> list[str]:
        return [c["detail"] for c in self.checks if not c["passed"]]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "reasons": self.reasons}


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def comparability_key(report: dict[str, Any]) -> dict[str, Any]:
    """The facts two reports must share before their test metrics are comparable."""
    split = report.get("split", {})
    return {
        "evaluation": report.get("evaluation"),
        "source": report.get("source"),
        "symbol": report.get("symbol"),
        "dataset_sha256": report.get("dataset_sha256"),
        "test_start_utc": split.get("test_start_utc"),
        "test_end_utc": split.get("test_end_utc"),
        "test_rows": split.get("test_rows"),
    }


class ModelRegistry:
    def __init__(
        self, root: Path, name: str = "btc_1h_forecaster", *, create: bool = True
    ) -> None:
        if not name.replace("_", "").replace("-", "").isalnum() or len(name) > 64:
            raise ValueError("Registry name must be short and alphanumeric")
        self.root = root / name
        self.artifacts = self.root / "artifacts"
        self.state_path = self.root / "registry.json"
        self.audit_path = self.root / "audit.jsonl"
        if create:
            self.artifacts.mkdir(parents=True, exist_ok=True)
        elif not self.artifacts.is_dir():
            raise FileNotFoundError(f"No model registry at {self.root}")

    # -- storage ---------------------------------------------------------

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with (self.root / ".lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {"versions": {}, "production": None, "previous_production": []}
        state: dict[str, Any] = json.loads(self.state_path.read_text())
        return state

    def _write_state(self, state: dict[str, Any]) -> None:
        with tempfile.NamedTemporaryFile(
            "wb", dir=self.root, delete=False, prefix=".registry-"
        ) as handle:
            handle.write(_canonical(state) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(handle.name, self.state_path)

    def _events(self) -> list[dict[str, Any]]:
        if not self.audit_path.exists():
            return []
        return [
            json.loads(line)
            for line in self.audit_path.read_text().splitlines()
            if line
        ]

    def _append(
        self, event: str, version: str | None, actor: str, **details: Any
    ) -> None:
        events = self._events()
        record = {
            "seq": len(events),
            "prev": events[-1]["hash"] if events else GENESIS,
            "event": event,
            "version": version,
            "actor": actor,
            "at": _now(),
            "details": details,
        }
        record["hash"] = hashlib.sha256(_canonical(record)).hexdigest()
        with self.audit_path.open("ab") as handle:
            handle.write(_canonical(record) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())

    @staticmethod
    def _actor(actor: str) -> str:
        if not actor or len(actor) > ACTOR_MAX or not actor.isprintable():
            raise ValueError("Actor must be a short printable identifier")
        return actor

    # -- reads -----------------------------------------------------------

    def report(self, version: str) -> dict[str, Any]:
        if version not in self.state()["versions"]:
            raise KeyError(f"Unknown model version {version[:12]}")
        return read_report(self.artifacts / f"{version}.json", version)

    def production(self) -> str | None:
        production: str | None = self.state()["production"]
        return production

    # -- writes ----------------------------------------------------------

    def register(self, report: dict[str, Any], *, actor: str) -> str:
        actor = self._actor(actor)
        with self._locked():
            version = register_report(self.artifacts, report)
            state = self.state()
            if version in state["versions"]:
                return version
            state["versions"][version] = {
                "stage": "candidate",
                "model_version": report.get("version"),
                "registered_at": _now(),
            }
            self._write_state(state)
            self._append(
                "registered", version, actor, model_version=report.get("version")
            )
            return version

    def evaluate_gate(
        self, version: str, policy: PromotionPolicy, *, drift_status: str | None = None
    ) -> GateDecision:
        report = self.report(version)
        champion = self.production()
        decision = GateDecision(approved=False, version=version, champion=champion)

        def check(name: str, passed: bool, detail: str) -> bool:
            decision.checks.append({"check": name, "passed": passed, "detail": detail})
            return passed

        try:
            model = _losses(report, policy.model_key)
            baselines = {k: _losses(report, k) for k in policy.baseline_keys}
            rows = int(report["split"]["test_rows"])
        except (KeyError, TypeError, ValueError) as exc:
            check("report_complete", False, f"report incomplete: {exc}")
            return decision
        if not check(
            "report_complete",
            len(model) == rows
            and all(set(v) == set(model) for v in baselines.values()),
            f"{len(model)} aligned predictions for a {rows}-row test split",
        ):
            return decision
        check(
            "test_rows",
            rows >= policy.min_test_rows,
            f"{rows} test rows (minimum {policy.min_test_rows})",
        )
        targets = sorted(model)
        model_loss = [model[t] for t in targets]
        best_name = min(baselines, key=lambda k: math.fsum(baselines[k].values()))
        test = non_inferiority(
            model_loss,
            [baselines[best_name][t] for t in targets],
            policy.margin_vs_baseline,
        )
        decision.statistics["vs_baseline"] = {"comparator": best_name, **test}
        check(
            "non_inferior_to_baseline",
            test["p_value"] < policy.significance,
            f"MAE {test['relative_mae_difference']:+.2%} vs {best_name}, "
            f"margin {policy.margin_vs_baseline:.1%}, p={test['p_value']:.3g}",
        )
        if champion is not None and champion != version:
            champion_report = self.report(champion)
            same = comparability_key(report) == comparability_key(champion_report)
            if check(
                "comparable_to_champion",
                same,
                "same data and test window as the champion"
                if same
                else "scored on different data or test window than the champion",
            ):
                champion_losses = _losses(champion_report, policy.model_key)
                if check(
                    "champion_targets_match",
                    set(champion_losses) == set(model),
                    "champion and challenger forecast the same targets",
                ):
                    test = non_inferiority(
                        model_loss,
                        [champion_losses[t] for t in targets],
                        policy.margin_vs_champion,
                    )
                    decision.statistics["vs_champion"] = test
                    check(
                        "non_inferior_to_champion",
                        test["p_value"] < policy.significance,
                        f"MAE {test['relative_mae_difference']:+.2%} vs champion, "
                        f"margin {policy.margin_vs_champion:.1%}, p={test['p_value']:.3g}",
                    )
        if policy.block_on_drift:
            check(
                "no_live_drift",
                drift_status != "drift",
                f"live drift monitor status: {drift_status or 'not supplied'}",
            )
        decision.approved = all(c["passed"] for c in decision.checks)
        return decision

    def promote(
        self,
        version: str,
        policy: PromotionPolicy,
        *,
        actor: str,
        drift_status: str | None = None,
    ) -> GateDecision:
        actor = self._actor(actor)
        with self._locked():
            decision = self.evaluate_gate(version, policy, drift_status=drift_status)
            self._append(
                "gate",
                version,
                actor,
                approved=decision.approved,
                checks=decision.checks,
                statistics=decision.statistics,
                policy=asdict(policy),
            )
            if not decision.approved:
                return decision
            state = self.state()
            previous = state["production"]
            if previous == version:
                return decision
            if previous is not None:
                state["versions"][previous]["stage"] = "archived"
                state["previous_production"].append(previous)
            state["versions"][version]["stage"] = "production"
            state["production"] = version
            self._write_state(state)
            self._append("promoted", version, actor, replaced=previous)
            return decision

    def rollback(self, *, actor: str, reason: str) -> str:
        """Restore the previous production version; the current one is archived."""
        actor = self._actor(actor)
        if not reason or len(reason) > 500:
            raise ValueError("Rollback needs a reason of at most 500 characters")
        with self._locked():
            state = self.state()
            if state["production"] is None or not state["previous_production"]:
                raise ValueError("No previous production version to roll back to")
            current = state["production"]
            restored = state["previous_production"].pop()
            state["versions"][current]["stage"] = "archived"
            state["versions"][restored]["stage"] = "production"
            state["production"] = restored
            self._write_state(state)
            self._append(
                "rolled_back", restored, actor, replaced=current, reason=reason
            )
            return restored

    # -- integrity -------------------------------------------------------

    def verify(self) -> dict[str, Any]:
        """Check the hash chain and that replaying the log reproduces the state."""
        events = self._events()
        previous = GENESIS
        stages: dict[str, str] = {}
        production: str | None = None
        history: list[str] = []
        for seq, record in enumerate(events):
            claimed = record.get("hash")
            body = {k: v for k, v in record.items() if k != "hash"}
            if record.get("seq") != seq or record.get("prev") != previous:
                raise ValueError(f"Audit chain broken at event {seq}")
            if hashlib.sha256(_canonical(body)).hexdigest() != claimed:
                raise ValueError(f"Audit event {seq} was modified")
            previous = str(claimed)
            version = record["version"]
            if record["event"] == "registered":
                stages[version] = "candidate"
            elif record["event"] == "promoted":
                if production is not None:
                    stages[production] = "archived"
                    history.append(production)
                stages[version] = "production"
                production = version
            elif record["event"] == "rolled_back":
                if production is not None:
                    stages[production] = "archived"
                stages[history.pop()] = "production"
                production = version
        state = self.state()
        recorded = {v: meta["stage"] for v, meta in state["versions"].items()}
        if recorded != stages or state["production"] != production:
            raise ValueError("Registry state does not match the audit log")
        for version in recorded:
            read_report(self.artifacts / f"{version}.json", version)
        return {
            "events": len(events),
            "versions": len(recorded),
            "production": production,
        }
