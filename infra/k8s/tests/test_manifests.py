"""Policy checks on the rendered overlays. No cluster needed.

Each rule exists because the manifests broke it, or because breaking it would
only show up at run time.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

K8S = Path(__file__).resolve().parents[1]
OVERLAYS = ("kind", "production")
WORKLOADS = {"Deployment", "StatefulSet", "Job", "Pod"}
OURS = ("sentinance/api", "sentinance/web")


def render(overlay: str) -> list[dict]:
    path = K8S / "overlays" / overlay
    if overlay == "kind":
        subprocess.run([path / "generate-secrets.sh"], check=True, capture_output=True)
    command = (
        ["kustomize", "build", str(path)]
        if shutil.which("kustomize")
        else ["kubectl", "kustomize", str(path)]
    )
    result = subprocess.run(command, capture_output=True, check=False, text=True)
    assert result.returncode == 0, result.stderr
    assert "deprecated" not in result.stderr.lower(), result.stderr
    return [doc for doc in yaml.safe_load_all(result.stdout) if doc]


@pytest.fixture(scope="module", params=OVERLAYS)
def docs(request) -> list[dict]:
    return render(request.param)


def pod_spec(doc: dict) -> dict:
    return doc["spec"] if doc["kind"] == "Pod" else doc["spec"]["template"]["spec"]


def pod_labels(doc: dict) -> dict:
    owner = doc if doc["kind"] == "Pod" else doc["spec"]["template"]
    return owner["metadata"].get("labels", {})


def workloads(docs: list[dict]) -> list[dict]:
    found = [doc for doc in docs if doc["kind"] in WORKLOADS]
    assert len(found) >= 9, "the overlay lost workloads"
    return found


def containers(docs: list[dict]):
    for doc in workloads(docs):
        spec = pod_spec(doc)
        for container in spec.get("initContainers", []) + spec["containers"]:
            yield (
                f"{doc['kind']}/{doc['metadata']['name']}/{container['name']}",
                container,
            )


def by_name(docs: list[dict], kind: str, name: str) -> dict:
    return next(d for d in docs if d["kind"] == kind and d["metadata"]["name"] == name)


def test_every_image_is_a_valid_pinned_reference(docs):
    reference = re.compile(r"^[a-z0-9./-]+:[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$")
    for name, container in containers(docs):
        assert reference.match(container["image"]), f"{name}: {container['image']}"
        assert not container["image"].endswith(":latest"), name


def test_no_unexpanded_shell_variables(docs):
    for doc in workloads(docs):
        assert "${" not in yaml.safe_dump(doc), doc["metadata"]["name"]


def test_pods_meet_the_restricted_standard(docs):
    for doc in workloads(docs):
        context = pod_spec(doc)["securityContext"]
        assert context["runAsNonRoot"] is True, doc["metadata"]["name"]
        assert context["runAsUser"] > 0
        assert context["seccompProfile"]["type"] == "RuntimeDefault"
    for name, container in containers(docs):
        context = container["securityContext"]
        assert context["allowPrivilegeEscalation"] is False, name
        assert context["capabilities"]["drop"] == ["ALL"], name


def test_our_containers_have_a_read_only_root_filesystem(docs):
    checked = [
        container["securityContext"]["readOnlyRootFilesystem"]
        for _, container in containers(docs)
        if container["image"].startswith(OURS)
    ]
    assert checked and all(checked)


def test_every_container_is_bounded(docs):
    for name, container in containers(docs):
        for side in ("requests", "limits"):
            assert {"cpu", "memory"} <= container["resources"][side].keys(), name


def test_service_links_are_off(docs):
    """A Service named kafka would otherwise inject KAFKA_PORT as broker config."""
    for doc in workloads(docs):
        assert pod_spec(doc)["enableServiceLinks"] is False, doc["metadata"]["name"]


def test_api_probes_send_a_host_the_allowlist_accepts(docs):
    allowed = by_name(docs, "ConfigMap", "sentinance-config")["data"][
        "SENTINANCE_ALLOWED_HOSTS"
    ].split(",")
    api = pod_spec(by_name(docs, "Deployment", "api"))["containers"][0]
    for probe in ("startupProbe", "livenessProbe", "readinessProbe"):
        headers = {
            h["name"]: h["value"] for h in api[probe]["httpGet"].get("httpHeaders", [])
        }
        assert headers.get("Host") in allowed, probe


def test_database_url_is_built_from_the_one_password(docs):
    seen = 0
    for name, container in containers(docs):
        env = container.get("env", [])
        names = [item["name"] for item in env]
        if "DATABASE_URL" not in names:
            continue
        seen += 1
        # Kubernetes expands $(VAR) only for variables declared earlier.
        assert names.index("POSTGRES_PASSWORD") < names.index("DATABASE_URL"), name
        url = env[names.index("DATABASE_URL")]["value"]
        assert ":$(POSTGRES_PASSWORD)@postgres:5432/" in url, name
    assert seen == 5


def test_no_credentials_are_committed():
    for path in K8S.rglob("*.yaml"):
        for doc in yaml.safe_load_all(path.read_text()):
            assert not doc or doc.get("kind") != "Secret", path
    assert not [d for d in render("production") if d["kind"] == "Secret"]


def test_required_secret_keys_are_supplied_by_the_kind_overlay():
    docs = render("kind")
    supplied = by_name(docs, "Secret", "sentinance-secrets")["data"].keys()
    for name, container in containers(docs):
        for item in container.get("env", []):
            ref = item.get("valueFrom", {}).get("secretKeyRef")
            if ref and not ref.get("optional"):
                assert ref["key"] in supplied, f"{name} needs {ref['key']}"


def test_services_select_pods_and_target_their_ports(docs):
    for service in (d for d in docs if d["kind"] == "Service"):
        name, selector = service["metadata"]["name"], service["spec"]["selector"]
        matched = [
            w for w in workloads(docs) if selector.items() <= pod_labels(w).items()
        ]
        assert len(matched) == 1, f"{name} selects {len(matched)} workloads"
        ports = {
            port["name"]
            for c in pod_spec(matched[0])["containers"]
            for port in c.get("ports", [])
        }
        assert {p["targetPort"] for p in service["spec"]["ports"]} <= ports, name


def test_autoscaled_workloads_do_not_also_set_replicas(docs):
    targets = [
        d["spec"]["scaleTargetRef"]["name"]
        for d in docs
        if d["kind"] == "HorizontalPodAutoscaler"
    ]
    assert sorted(targets) == ["api", "web"]
    for name in targets:
        assert "replicas" not in by_name(docs, "Deployment", name)["spec"]


def test_network_policies_cover_every_service(docs):
    policies = [d for d in docs if d["kind"] == "NetworkPolicy"]
    assert any(
        p["spec"]["podSelector"] == {} and p["spec"]["policyTypes"] == ["Ingress"]
        for p in policies
    ), "no default deny"
    for service in (d for d in docs if d["kind"] == "Service"):
        name = service["metadata"]["name"]
        policy = by_name(docs, "NetworkPolicy", f"{name}-clients")["spec"]
        assert policy["podSelector"]["matchLabels"] == service["spec"]["selector"]
        allowed = {p["port"] for rule in policy["ingress"] for p in rule["ports"]}
        assert allowed == {p["port"] for p in service["spec"]["ports"]}, name


def test_clients_carry_the_access_label_for_each_host_they_use(docs):
    """Catches a new dependency whose traffic the default deny would drop."""
    config = by_name(docs, "ConfigMap", "sentinance-config")["data"]
    for doc in workloads(docs):
        labels = pod_labels(doc)
        spec = pod_spec(doc)
        values = []
        for container in spec.get("initContainers", []) + spec["containers"]:
            values += [item.get("value", "") for item in container.get("env", [])]
            if container.get("envFrom"):
                values += config.values()
        text = "\n".join(values)
        for host, pattern in {
            "postgres": r"@postgres:5432",
            "redis": r"redis://redis:",
            # Also matches advertised listeners: a broker, and any admin tool
            # run beside it, is redirected to that address.
            "kafka": r"(^|//)kafka:9092",
            "qdrant": r"//qdrant:",
            "api": r"//api:8000",
        }.items():
            if re.search(pattern, text, re.MULTILINE):
                assert labels.get(f"sentinance.io/access-{host}") == "true", (
                    f"{doc['metadata']['name']} uses {host}"
                )
