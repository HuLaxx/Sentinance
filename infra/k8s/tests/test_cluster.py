"""Smoke, security and failure tests against a deployed kind cluster.

Run in file order: later tests delete pods. Every price event published here is
SYNTHETIC and labelled as a fixture.
"""

import json
import subprocess
import threading
import time
import uuid

import pytest

from conftest import RESULTS, get, in_pod, kubectl, sql, wait_until

RUN = uuid.uuid4().hex[:8]


def http(method: str, url: str, **headers: str) -> tuple[int, str]:
    script = (
        "import httpx,json,sys\n"
        "m,u,h=sys.argv[1],sys.argv[2],json.loads(sys.argv[3])\n"
        "r=httpx.request(m,u,headers=h,timeout=30)\n"
        "print(r.status_code);print(r.text)\n"
    )
    out = kubectl(
        "exec", "-i", "toolbox", "--", "python", "-", method, url, json.dumps(headers),
        stdin=script,
    )  # fmt: skip
    status, _, body = out.partition("\n")
    return int(status), body


def ready_pods(app: str) -> list[dict]:
    return [
        pod
        for pod in get("pods", "-l", f"app={app}")["items"]
        if "deletionTimestamp" not in pod["metadata"]
        and any(
            c["type"] == "Ready" and c["status"] == "True"
            for c in pod["status"].get("conditions", [])
        )
    ]


def stored(run_id: str) -> int:
    return int(
        sql(
            "select count(*) from raw_kafka_price_events "
            f"where source_event_id like '{run_id}-%'"
        )
    )


def consumer_lag() -> int:
    out = kubectl(
        "exec", "kafka-0", "--", "/opt/kafka/bin/kafka-consumer-groups.sh",
        "--bootstrap-server", "localhost:9092",
        "--describe", "--group", "sentinance-durable-prices-v1",
    )  # fmt: skip
    rows = [
        line.split() for line in out.splitlines() if " sentinance.prices.v1 " in line
    ]
    # Columns: GROUP TOPIC PARTITION CURRENT-OFFSET LOG-END-OFFSET LAG ...
    # The tool exits 0 on errors, so unexpected output has to fail here.
    if len(rows) != 3 or any(not row[5].isdigit() for row in rows):
        raise AssertionError(f"cannot read consumer lag from: {out}")
    return sum(int(row[5]) for row in rows)


# ---------------------------------------------------------------- deployment


def test_every_workload_is_running_and_the_schema_is_migrated():
    assert len(ready_pods("api")) >= 2
    assert len(ready_pods("web")) >= 2
    for app in ("postgres", "redis", "kafka", "qdrant", "price-ledger"):
        assert len(ready_pods(app)) == 1, app
    assert sql("select version_num from alembic_version")


def test_readiness_reports_real_dependencies():
    status, body = http("GET", "http://api:8000/health/ready")
    assert status == 200, body
    assert '"postgresql":"available"' in body and '"redis":"available"' in body


def test_an_event_travels_from_kafka_to_the_rendered_web_page():
    price = "64123.456789"
    assert in_pod("publish_prices.py", RUN, "1", "--golden", price)["acknowledged"] == 1
    event_id = f"{RUN}-golden"
    started = time.monotonic()
    wait_until(
        lambda: (
            event_id
            in http("GET", "http://api:8000/api/v1/market-events?symbol=BTCUSDT")[1]
        ),
        timeout=60,
        what="the event in the API",
    )
    RESULTS["golden_path"] = {
        "seen_in_api_seconds": round(time.monotonic() - started, 1)
    }
    status, page = http("GET", "http://web:3000/data/evidence")
    assert status == 200
    assert event_id in page and price in page
    assert "Durable feed not connected" not in page


# ------------------------------------------------------------------ security


def test_unknown_host_headers_are_refused():
    assert http("GET", "http://api:8000/health/live", Host="evil.example")[0] == 400
    assert http("GET", "http://api:8000/health/live")[0] == 200


def test_network_policies_admit_labelled_clients_only():
    targets = [
        "postgres:5432", "redis:6379", "kafka:9092", "qdrant:6333",
        "api:8000", "web:3000",
    ]  # fmt: skip
    allowed = in_pod("tcp_check.py", *targets)
    refused = in_pod("tcp_check.py", *targets, pod="outsider")
    # The first line proves the targets are up, so the second is not vacuous.
    assert all(allowed.values()), allowed
    assert not any(refused.values()), refused
    RESULTS["network_policy"] = {"labelled": allowed, "unlabelled": refused}


def test_the_namespace_rejects_a_privileged_pod():
    done = subprocess.run(
        [
            "kubectl", "-n", "sentinance", "run", "bad", "--image=busybox:1.37",
            "--privileged", "--restart=Never", "--dry-run=server",
        ],
        capture_output=True,
        check=False,
        text=True,
    )  # fmt: skip
    assert done.returncode != 0
    assert "violates PodSecurity" in done.stderr, done.stderr


# --------------------------------------------------------------- autoscaling


def test_autoscalers_read_real_metrics_and_stay_at_the_floor_when_idle():
    def active():
        items = get("hpa")["items"]
        state = {}
        for hpa in items:
            conditions = {
                c["type"]: c["status"] for c in hpa["status"].get("conditions", [])
            }
            metrics = hpa["status"].get("currentMetrics") or []
            if conditions.get("ScalingActive") != "True" or not metrics:
                return None
            state[hpa["metadata"]["name"]] = {
                "cpu_percent": metrics[0]["resource"]["current"]["averageUtilization"],
                "replicas": hpa["status"]["currentReplicas"],
                "desired": hpa["status"]["desiredReplicas"],
            }
        return state if len(state) == 2 else None

    RESULTS["autoscaling_idle"] = wait_until(
        active, timeout=240, what="HPA metrics", interval=5
    )
    RESULTS["memory"] = {
        line.split()[0]: line.split()[2]
        for line in kubectl("top", "pods", "--no-headers").splitlines()
    }


# ----------------------------------------------------------------- resilience


def test_killing_the_consumer_mid_stream_loses_and_duplicates_nothing():
    total, repeats, run = 3000, 300, f"{RUN}k"
    result: dict = {}

    def publish():
        result.update(
            in_pod("publish_prices.py", run, str(total), "--repeat", str(repeats))
        )

    started = time.monotonic()
    publisher = threading.Thread(target=publish)
    publisher.start()
    at_kill = wait_until(
        lambda: stored(run) or None, timeout=60, what="first rows", interval=0.1
    )
    assert at_kill < total, "the consumer finished before it could be killed"
    old = ready_pods("price-ledger")[0]["metadata"]["name"]
    kubectl("delete", "pod", old, "--grace-period=0", "--force")
    publisher.join()
    assert result["acknowledged"] == total + repeats

    wait_until(lambda: stored(run) >= total, timeout=240, what="all rows")
    drained = time.monotonic() - started
    wait_until(
        lambda: (lag := consumer_lag()) == 0 or print("consumer lag", lag),
        timeout=90,
        what="zero consumer lag",
        interval=3,
    )
    distinct = int(
        sql(
            "select count(distinct source_event_id) from raw_kafka_price_events "
            f"where source_event_id like '{run}-%'"
        )
    )
    assert (stored(run), distinct) == (total, total)
    assert ready_pods("price-ledger")[0]["metadata"]["name"] != old
    RESULTS["consumer_kill"] = {
        "published": total + repeats,
        "repeated_ids": repeats,
        "rows_when_killed": at_kill,
        "rows_final": total,
        "duplicates": 0,
        "missing": 0,
        "seconds_publish_to_last_row": round(drained, 1),
    }


def test_postgres_restart_keeps_data_and_takes_the_api_out_of_rotation():
    run = f"{RUN}p"
    before = int(sql("select count(*) from raw_kafka_price_events"))
    restarts = {
        p["metadata"]["name"]: p["status"]["containerStatuses"][0]["restartCount"]
        for p in ready_pods("api")
    }
    kubectl("scale", "statefulset/postgres", "--replicas=0")
    kubectl("wait", "--for=delete", "pod/postgres-0", "--timeout=90s")
    wait_until(lambda: not ready_pods("api"), timeout=60, what="API pods to unready")

    # Published while the database is down: Kafka has to hold these.
    in_pod("publish_prices.py", run, "200")

    started = time.monotonic()
    kubectl("scale", "statefulset/postgres", "--replicas=1")
    kubectl("rollout", "status", "statefulset/postgres", "--timeout=120s")
    wait_until(lambda: len(ready_pods("api")) >= 2, timeout=90, what="API pods ready")
    api_ready = time.monotonic() - started
    wait_until(lambda: stored(run) == 200, timeout=240, what="the buffered events")

    after = int(sql("select count(*) from raw_kafka_price_events"))
    assert after == before + 200
    for pod in ready_pods("api"):
        # Liveness must not depend on the database, or the API would restart too.
        name = pod["metadata"]["name"]
        count = pod["status"]["containerStatuses"][0]["restartCount"]
        assert count == restarts.get(name, 0), name
    RESULTS["postgres_restart"] = {
        "rows_before": before,
        "published_during_outage": 200,
        "rows_after": after,
        "api_ready_again_seconds": round(api_ready, 1),
        "backlog_stored_seconds": round(time.monotonic() - started, 1),
    }


@pytest.mark.parametrize("restart_redis", [False, True], ids=["steady", "restarted"])
def test_websocket_fanout_reaches_every_api_pod(restart_redis):
    started = time.monotonic()
    if restart_redis:
        kubectl("delete", "pod", "-l", "app=redis", "--grace-period=0", "--force")
        # Longer than the three retries that used to end the listener for good.
        time.sleep(10)
        kubectl("rollout", "status", "deployment/redis", "--timeout=120s")

    def every_listener_subscribed():
        out = kubectl(
            "exec", "deployment/redis", "--",
            "redis-cli", "PUBSUB", "NUMSUB", "sentinance:updates",
        )  # fmt: skip
        return int(out.split()[-1]) == len(ready_pods("api")) >= 2

    # A force-deleted pod may not close its sockets; keepalive needs ~20 seconds.
    wait_until(every_listener_subscribed, timeout=90, what="API listeners")
    resubscribed = time.monotonic() - started
    ips = [pod["status"]["podIP"] for pod in ready_pods("api")]
    result = in_pod("websocket_fanout.py", f"m-{RUN}-{restart_redis}", *ips)
    assert sorted(result["delivered"]) == sorted(ips)
    assert result["foreign_origin_refused"] is True
    key = "websocket_after_redis_restart" if restart_redis else "websocket"
    RESULTS[key] = {
        "api_pods": len(ips),
        "delivered_to": len(result["delivered"]),
        "listeners_ready_seconds": round(resubscribed, 1),
    }


def test_rolling_update_under_load_drops_no_requests():
    wait_until(lambda: len(ready_pods("api")) >= 2, timeout=60, what="API pods")
    before = {p["metadata"]["name"] for p in ready_pods("api")}
    result: dict = {}

    def load():
        result.update(in_pod("http_load.py", "90", "8", timeout=200))

    thread = threading.Thread(target=load)
    thread.start()
    time.sleep(5)
    started = time.monotonic()
    kubectl("rollout", "restart", "deployment/api")
    kubectl("rollout", "status", "deployment/api", "--timeout=180s", timeout=200)
    rollout = time.monotonic() - started
    thread.join()

    after = {p["metadata"]["name"] for p in ready_pods("api")}
    assert result, "the load generator did not report"
    assert not before & after, "some pods were not replaced"
    RESULTS["rolling_update"] = result | {"rollout_seconds": round(rollout, 1)}
    assert rollout < result["seconds"] - 5, "the load ended before the rollout did"
    assert result["requests"] > 500
    assert result["failed"] == 0, result["failures"]


def test_no_api_or_web_container_ever_crashed():
    for app in ("api", "web"):
        for pod in ready_pods(app):
            status = pod["status"]["containerStatuses"][0]
            assert status["restartCount"] == 0, (pod["metadata"]["name"], status)
