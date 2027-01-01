"""Model registry: promotion gate, non-inferiority test, rollback and audit integrity."""

import json
import math
import random
import threading
from datetime import UTC, datetime, timedelta

import pytest

from forecast_model import evaluate_model
from model_registry import (
    GENESIS,
    ModelRegistry,
    PromotionPolicy,
    comparability_key,
    newey_west_lag,
    non_inferiority,
)

START = datetime(2026, 1, 1, tzinfo=UTC)


def make_report(model_noise, *, rows=200, seed=0, start=START, version="m", bias=0.0):
    """A report whose model error has ``model_noise`` x the naive error's volatility."""
    rng = random.Random(seed)
    prices = [100.0]
    for _ in range(rows):
        prices.append(prices[-1] * math.exp(rng.gauss(0, 0.01)))
    noise_rng = random.Random(seed + 10_000)
    predictions = []
    for i in range(1, rows + 1):
        last, actual = prices[i - 1], prices[i]
        model = actual * math.exp(noise_rng.gauss(bias, model_noise * 0.01))
        predictions.append(
            {
                "target_utc": (start + timedelta(hours=i)).isoformat(),
                "actual": actual,
                "last_close": last,
                "ridge_ar1": model,
            }
        )
    mae = {
        key: sum(abs(r[key] - r["actual"]) for r in predictions) / rows
        for key in ("last_close", "ridge_ar1")
    }
    return {
        "version": version,
        "evaluation": "unit_v1",
        "source": "unit",
        "symbol": "BTCUSDT",
        "dataset_sha256": "d" * 64,
        "split": {
            "test_rows": rows,
            "test_start_utc": predictions[0]["target_utc"],
            "test_end_utc": predictions[-1]["target_utc"],
        },
        "test_metrics": {k: {"mae": v} for k, v in mae.items()},
        "predictions": predictions,
    }


@pytest.fixture
def registry(tmp_path):
    return ModelRegistry(tmp_path)


# -- statistics -------------------------------------------------------------


def test_newey_west_lag_grows_slowly():
    assert newey_west_lag(100) == 4
    assert newey_west_lag(500) == 5
    assert newey_west_lag(10) == 2


def test_non_inferiority_recognises_equal_better_and_worse():
    rng = random.Random(1)
    base = [abs(rng.gauss(0, 1)) for _ in range(500)]
    same = non_inferiority(base, base, margin=0.01)
    assert same["mean_loss_difference"] == 0.0
    assert same["p_value"] == 0.0  # zero variance, strictly inside the margin
    worse = non_inferiority([b * 1.5 for b in base], base, margin=0.01)
    assert worse["p_value"] > 0.99
    assert worse["relative_mae_difference"] == pytest.approx(0.5)
    noisy = [b + rng.gauss(0, 0.05) for b in base]
    assert non_inferiority(noisy, base, margin=0.05)["p_value"] < 0.05
    exactly_margin = non_inferiority([b * 1.01 for b in base], base, margin=0.01)
    assert exactly_margin["p_value"] == pytest.approx(0.5, abs=1e-6)
    with pytest.raises(ValueError):
        non_inferiority([1.0] * 5, [1.0] * 5, margin=0.0)
    with pytest.raises(ValueError):
        non_inferiority([1.0] * 20, [1.0] * 19, margin=0.0)


def test_non_inferiority_hac_variance_widens_for_autocorrelated_differences():
    rng = random.Random(2)
    shocks = [rng.gauss(0, 1) for _ in range(600)]
    ar = [shocks[0]]
    for shock in shocks[1:]:
        ar.append(0.8 * ar[-1] + shock)
    base = [5.0] * 600
    iid = non_inferiority([5.0 + s for s in shocks], base, margin=0.0)
    correlated = non_inferiority([5.0 + a for a in ar], base, margin=0.0)
    # Same order of mean, but the AR(1) differences need a much larger standard error.
    assert abs(correlated["z"]) / abs(correlated["mean_loss_difference"]) < abs(
        iid["z"]
    ) / abs(iid["mean_loss_difference"])


def test_policy_validation():
    with pytest.raises(ValueError):
        PromotionPolicy(significance=0.6)
    with pytest.raises(ValueError):
        PromotionPolicy(margin_vs_baseline=-0.1)
    with pytest.raises(ValueError):
        PromotionPolicy(baseline_keys=())


# -- registration and gate ---------------------------------------------------


def test_register_is_idempotent_and_audited(registry):
    report = make_report(0.2)
    first = registry.register(report, actor="ci")
    assert registry.register(report, actor="ci") == first
    assert registry.state()["versions"][first]["stage"] == "candidate"
    assert registry.report(first)["version"] == "m"
    assert registry.verify() == {"events": 1, "versions": 1, "production": None}
    with pytest.raises(KeyError):
        registry.report("f" * 64)


def test_first_model_is_promoted_when_non_inferior(registry):
    version = registry.register(make_report(0.2), actor="ci")
    decision = registry.promote(
        version, PromotionPolicy(), actor="ci", drift_status="ok"
    )
    assert decision.approved, decision.reasons
    assert registry.production() == version
    assert registry.state()["versions"][version]["stage"] == "production"
    assert decision.statistics["vs_baseline"]["comparator"] == "last_close"
    assert decision.to_dict()["reasons"] == []


def test_model_worse_than_baseline_is_rejected(registry):
    version = registry.register(make_report(1.5), actor="ci")
    decision = registry.promote(
        version, PromotionPolicy(), actor="ci", drift_status="ok"
    )
    assert not decision.approved
    assert [c["check"] for c in decision.checks if not c["passed"]] == [
        "non_inferior_to_baseline"
    ]
    assert registry.production() is None
    events = [json.loads(line) for line in registry.audit_path.read_text().splitlines()]
    assert events[-1]["event"] == "gate" and events[-1]["details"]["approved"] is False


def test_challenger_must_be_comparable_and_not_worse_than_champion(registry):
    policy = PromotionPolicy()
    champion = registry.register(make_report(0.1, version="a"), actor="ci")
    assert registry.promote(champion, policy, actor="ci", drift_status="ok").approved
    other_window = make_report(0.1, version="b", start=START + timedelta(days=30))
    decision = registry.promote(
        registry.register(other_window, actor="ci"),
        policy,
        actor="ci",
        drift_status="ok",
    )
    assert not decision.approved
    assert "comparable_to_champion" in [
        c["check"] for c in decision.checks if not c["passed"]
    ]
    worse = make_report(0.6, version="c")
    decision = registry.promote(
        registry.register(worse, actor="ci"), policy, actor="ci", drift_status="ok"
    )
    assert not decision.approved
    failed = [c["check"] for c in decision.checks if not c["passed"]]
    assert failed == ["non_inferior_to_champion"]
    assert registry.production() == champion


def test_drift_blocks_promotion_unless_policy_allows(registry):
    version = registry.register(make_report(0.2), actor="ci")
    blocked = registry.promote(
        version, PromotionPolicy(), actor="ci", drift_status="drift"
    )
    assert not blocked.approved and "live drift" in blocked.reasons[0]
    allowed = registry.promote(
        version, PromotionPolicy(block_on_drift=False), actor="ci", drift_status="drift"
    )
    assert allowed.approved


def test_incomplete_or_misaligned_reports_are_rejected(registry):
    report = make_report(0.2)
    del report["predictions"][0]["ridge_ar1"]
    decision = registry.evaluate_gate(
        registry.register(report, actor="ci"), PromotionPolicy()
    )
    assert not decision.approved and decision.checks[0]["check"] == "report_complete"
    short = make_report(0.2, version="short")
    short["split"]["test_rows"] = 10
    decision = registry.evaluate_gate(
        registry.register(short, actor="ci"), PromotionPolicy()
    )
    assert not decision.approved and "aligned predictions" in decision.reasons[0]
    tiny = make_report(0.2, rows=50, version="tiny")
    decision = registry.evaluate_gate(
        registry.register(tiny, actor="ci"), PromotionPolicy()
    )
    assert "test_rows" in [c["check"] for c in decision.checks if not c["passed"]]
    duplicate = make_report(0.2, version="dup")
    duplicate["predictions"][1]["target_utc"] = duplicate["predictions"][0][
        "target_utc"
    ]
    decision = registry.evaluate_gate(
        registry.register(duplicate, actor="ci"), PromotionPolicy()
    )
    assert "Duplicate" in decision.reasons[0]
    textual = make_report(0.2, version="text")
    textual["predictions"][0]["ridge_ar1"] = "101.0"
    decision = registry.evaluate_gate(
        registry.register(textual, actor="ci"), PromotionPolicy()
    )
    assert "not numeric" in decision.reasons[0]


def test_gate_accepts_existing_forecast_model_reports(registry):
    points = [
        (START + timedelta(minutes=i), 100.0 + math.sin(i / 3) + i * 0.01)
        for i in range(240)
    ]
    report = evaluate_model(points, train_end=100, validation_end=120)
    decision = registry.evaluate_gate(
        registry.register(report, actor="ci"),
        PromotionPolicy(baseline_keys=("last_close",)),
    )
    assert decision.checks[0] == {
        "check": "report_complete",
        "passed": True,
        "detail": "120 aligned predictions for a 120-row test split",
    }
    assert comparability_key(report)["test_rows"] == 120


# -- promotion history and rollback ------------------------------------------


def test_promotion_archives_champion_and_rollback_restores_it(registry):
    policy = PromotionPolicy()
    v1 = registry.register(make_report(0.3, version="v1"), actor="ci")
    v2 = registry.register(make_report(0.1, version="v2"), actor="ci")
    assert registry.promote(v1, policy, actor="ci", drift_status="ok").approved
    assert registry.promote(v2, policy, actor="ci", drift_status="ok").approved
    state = registry.state()
    assert state["versions"][v1]["stage"] == "archived"
    assert state["previous_production"] == [v1]
    assert registry.promote(v2, policy, actor="ci", drift_status="ok").approved  # no-op
    assert registry.rollback(actor="oncall", reason="degraded") == v1
    state = registry.state()
    assert state["production"] == v1
    assert state["versions"][v2]["stage"] == "archived"
    with pytest.raises(ValueError, match="previous production"):
        registry.rollback(actor="oncall", reason="again")
    audit = registry.verify()
    assert audit["production"] == v1 and audit["events"] == 8


def test_actor_and_reason_are_validated(registry):
    with pytest.raises(ValueError):
        registry.register(make_report(0.2), actor="")
    with pytest.raises(ValueError):
        registry.register(make_report(0.2), actor="x" * 65)
    with pytest.raises(ValueError):
        registry.rollback(actor="ci", reason="")
    with pytest.raises(ValueError):
        ModelRegistry(registry.root.parent, name="../escape")


def test_read_only_open_requires_an_existing_registry(tmp_path):
    with pytest.raises(FileNotFoundError):
        ModelRegistry(tmp_path / "missing", create=False)
    assert not (tmp_path / "missing").exists()


# -- audit integrity ---------------------------------------------------------


def _promoted(registry):
    policy = PromotionPolicy()
    v1 = registry.register(make_report(0.3, version="v1"), actor="ci")
    v2 = registry.register(make_report(0.1, version="v2"), actor="ci")
    registry.promote(v1, policy, actor="ci", drift_status="ok")
    registry.promote(v2, policy, actor="ci", drift_status="ok")
    return v1, v2


def test_verify_detects_edited_deleted_or_reordered_events(registry):
    _promoted(registry)
    lines = registry.audit_path.read_text().splitlines()
    assert json.loads(lines[0])["prev"] == GENESIS

    edited = json.loads(lines[2])
    edited["actor"] = "intruder"
    registry.audit_path.write_text(
        "\n".join([*lines[:2], json.dumps(edited), *lines[3:]]) + "\n"
    )
    with pytest.raises(ValueError, match="modified"):
        registry.verify()

    registry.audit_path.write_text("\n".join(lines[:1] + lines[2:]) + "\n")
    with pytest.raises(ValueError, match="broken"):
        registry.verify()

    registry.audit_path.write_text("\n".join(lines) + "\n")
    assert registry.verify()["events"] == len(lines)


def test_verify_detects_state_and_artifact_tampering(registry):
    v1, v2 = _promoted(registry)
    state = registry.state()
    state["production"] = v1
    registry.state_path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="does not match"):
        registry.verify()
    state["production"] = v2
    registry.state_path.write_text(json.dumps(state))
    registry.verify()
    artifact = registry.artifacts / f"{v2}.json"
    artifact.write_text(artifact.read_text().replace('"v2"', '"v9"'))
    with pytest.raises(ValueError, match="digest"):
        registry.verify()


def test_concurrent_promotions_keep_one_consistent_history(registry):
    policy = PromotionPolicy()
    versions = [
        registry.register(make_report(0.1, version=f"v{i}"), actor="ci")
        for i in range(6)
    ]
    errors = []

    def promote(version):
        try:
            registry.promote(version, policy, actor="ci", drift_status="ok")
        except Exception as exc:  # noqa: BLE001  # pragma: no cover - asserted below
            errors.append(exc)

    threads = [threading.Thread(target=promote, args=(v,)) for v in versions]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    audit = registry.verify()
    assert audit["production"] in versions
    stages = [meta["stage"] for meta in registry.state()["versions"].values()]
    assert stages.count("production") == 1
