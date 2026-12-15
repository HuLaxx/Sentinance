# Kubernetes: deployed to kind and tested in CI

**Status: verified on a disposable single-node kind cluster in CI, with
synthetic events. Not deployed to a hosted cluster.**

`infra/k8s` used to be manifests that had never been applied. CI now builds
both images, deploys the whole stack to [kind](https://kind.sigs.k8s.io/), and
tests it while pods are being deleted. How to run it:
[`infra/k8s/README.md`](../infra/k8s/README.md).

```mermaid
flowchart LR
  T[toolbox: synthetic events] --> K[(Kafka)]
  K --> L[price-ledger consumer]
  L --> P[(PostgreSQL)]
  M[db-migrate Job] --> P
  A[api x2, HPA] --> P
  A <--> R[(Redis)]
  W[web x2, HPA] --> A
  A -. optional .-> Q[(Qdrant)]
```

## Before

A throwaway CI run applied `main` (commit `ad38292`) to the same kind version:
[run 49642380399](https://github.com/HuLaxx/Sentinance/actions/runs/49642380399).
None of the four application pods started.

| Problem found | Where it showed | Fix |
| --- | --- | --- |
| Image names contained `${IMAGE_TAG:-latest}`, which `kubectl` does not expand and `envsubst` does not support | `InvalidImageName` on every api and web pod | Kustomize image tags per overlay |
| **The API image could not start at all.** Packages were in `/root/.local`, which its non-root user cannot read | `ModuleNotFoundError: uvicorn`, also with plain `docker run` | Virtual environment in `/opt/venv` |
| The image's requirements file lacked `PyJWT`, the `pydantic[email]` extra and the `bcrypt<5` pin | `ModuleNotFoundError: jwt`, once the first error was fixed | Files aligned, with a test that keeps them equal |
| A Service named `kafka` injects `KAFKA_PORT`, which the broker image reads as configuration | Kafka crash loop | `enableServiceLinks: false` |
| Kafka's controller voted through a Service that did not expose its port, and internal topics wanted three replicas | Found by reading | Loopback quorum, replication factor 1 |
| Probes send the pod IP as `Host`, which the production allowlist answers with 400 | Reproduced locally | Probes send `Host: api` |
| `DATABASE_URL` and `POSTGRES_PASSWORD` held different placeholder passwords | Found by reading | The URL is built from the one secret |
| No migration step, and Kafka and Qdrant were missing from the kustomization | Found by reading | Jobs, plus a schema gate |
| The web pods only set `NEXT_PUBLIC_*`, which is fixed at build time, so they would have shown demo prices | Found by reading | Runtime `API_BASE_URL` and `SENTINANCE_API_URL` |
| The API memory autoscaling target was 80% of a 256 MiB request | Found by reading | CPU only: idle pods hold their memory |

Testing failures then exposed bugs in the application itself:

- An API that started before Redis never became ready, even after Redis came up.
- A Redis outage ended the price stream task and, after three retries, the
  WebSocket listener. Readiness went green again, so nothing would have
  restarted the pod.
- If a Redis pod vanished without closing its connection, the listener waited on
  the dead socket. Dropping the packets locally, the old client had not noticed
  after 45 s. With TCP keepalive it notices in 19 s.
- After a Redis restart each pooled connection failed one command first.
- The Redis URL, which can contain a password, was written to the log.

## Design

- **Rollouts.** `maxUnavailable: 0`, a five-second `preStop` pause and a bounded
  graceful shutdown. The init container `wait_for_schema.py` holds new pods back
  until the migration Job has run. It also accepts a schema *newer* than the
  image, so a rollback is not blocked.
- **Delivery.** The consumer commits its Kafka offset after the PostgreSQL
  commit, and the table rejects repeated event IDs. Delivery is at-least-once
  with an idempotent sink, not a distributed exactly-once transaction.
- **Probes.** Liveness does not look at dependencies, so a database outage takes
  the API out of rotation but does not restart it.
- **Security.** The namespace enforces the `restricted` Pod Security Standard.
  Our own containers have read-only root filesystems. Traffic is denied unless a
  pod carries the matching `sentinance.io/access-*` label. No Secret is in Git:
  kind generates one, and production pods wait until an operator creates it.
- **The web server's HTTP rule.** It still requires HTTPS for its backend. One
  exact in-cluster host can be named as an exception, and the setting ignores
  any name that public DNS could resolve.

## Results

[Run 49655091422](https://github.com/HuLaxx/Sentinance/actions/runs/49655091422),
commit `fbe926d`, kind v0.31.0 (Kubernetes v1.35.0), GitHub-hosted runner,
synthetic events. **13 of 13 cluster tests and 26 of 26 manifest checks passed.**

| Scenario | Result |
| --- | --- |
| One event, Kafka to ledger to API to rendered web page | Visible in the API after 0.7 s, and present in the page HTML |
| Consumer pod force-deleted mid-stream | 3,300 events published, 300 of them repeated IDs. Deleted after 41 rows. 3,000 rows stored, 0 missing, 0 duplicated, consumer lag back to 0 |
| PostgreSQL stopped, 200 events published, then restarted | 3,001 earlier rows kept and all 200 stored within 19.2 s. API unready during the outage, ready 4.3 s after, with 0 restarts |
| Redis pod force-deleted | WebSocket clients on both API pods receive messages again. Listeners were back by the first check, 10.3 s after |
| API rolling update under load | 8,807 requests at 97.8/s with **0 failed**. p50/p95/p99 8.2/44.9/95.0 ms, rollout 19.0 s |
| Unlabelled pod tries six services | All refused. A labelled pod reaches all six |
| Unknown Host header, foreign WebSocket origin, privileged pod | All rejected |
| HPA with metrics-server | Reads real CPU, stays at two replicas when idle |
| Same release deployed again | Succeeds |

**Earlier runs.** Run
[49648469711](https://github.com/HuLaxx/Sentinance/actions/runs/49648469711)
handled 11,015 requests with 0 failures, and run
[49651065099](https://github.com/HuLaxx/Sentinance/actions/runs/49651065099)
handled 9,089 with 0 failures. Each of those runs failed one other test. The
first failed because the network policy blocked Kafka's own admin tools. The
second failed because the Redis listener did not come back within 60 s, which
led to the keepalive fix.

## Limits

- One node, so node loss, real load balancing and storage failover are untested.
  The load generator shares four vCPUs with everything else. The latencies
  describe a rollout on a CI runner and are **not a capacity benchmark**.
- The autoscaler is shown to read metrics, not to scale out.
- The keepalive path was proven locally by dropping packets. Whether a given CI
  run exercises it depends on how the deleted pod's network is torn down.
- Kafka, PostgreSQL and Redis are single instances without backups.
- No ingress controller, TLS or public DNS is tested. CI builds images but does
  not push them, so the manual deploy job needs a registry first.
- The live exchange feed is not part of these tests.
