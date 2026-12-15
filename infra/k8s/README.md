# Kubernetes deployment

Kustomize base plus two overlays. CI deploys the `kind` overlay to a real
(disposable) cluster on every relevant pull request and tests it, including pod
failures and a rolling update under load. Design and measured results:
[docs/P4_KUBERNETES_KIND.md](../../docs/P4_KUBERNETES_KIND.md).

**Nothing here is deployed to a hosted environment.** The `production` overlay
is a template with placeholder host names.

```text
base/
  namespace.yaml          restricted Pod Security Standard, enforced
  config.yaml             shared non-secret settings
  postgres.yaml           StatefulSet, the durable record
  redis.yaml              cache and WebSocket fan-out, no persistence
  kafka.yaml              single KRaft broker
  qdrant.yaml             vector store for the optional RAG path
  migrations.yaml         Jobs: Alembic migration, Kafka topics
  api.yaml  web.yaml      the two services
  price-ledger.yaml       Kafka to PostgreSQL consumer
  autoscaling.yaml        HPAs and PodDisruptionBudgets
  network-policies.yaml   default deny, then allow by pod label
overlays/
  kind/                   local and CI, generated credentials, test clients
  production/             template: ingress, host names, no Secret
tests/                    manifest rules and cluster tests
deploy.sh                 apply an overlay and wait until it works
```

## Run it locally

Needs Docker, [kind](https://kind.sigs.k8s.io/) and kubectl, and about 6 GB of
free memory. From the repository root:

```bash
make k8s-up      # cluster, images, deploy
make k8s-test    # the same tests CI runs; they delete pods
make k8s-down    # delete the cluster
```

Open the web app with
`kubectl -n sentinance port-forward svc/web 3000:3000`. The autoscalers show
`<unknown>` unless you also install metrics-server, as the
[CI workflow](../../.github/workflows/k8s-kind.yml) does.

## Deploy somewhere real

The operator has to supply these. Each one fails closed if it is missing.

1. **Images** in a registry the cluster can pull from. The browser bundle has
   its API address compiled in, so build the web image with it:
   ```bash
   docker build -t REGISTRY/sentinance-web:TAG apps/web \
     --build-arg NEXT_PUBLIC_API_URL=https://api.your-domain \
     --build-arg NEXT_PUBLIC_WS_URL=wss://api.your-domain/ws/prices
   docker build -t REGISTRY/sentinance-api:TAG apps/api
   cd infra/k8s/overlays/production
   kustomize edit set image sentinance/api=REGISTRY/sentinance-api:TAG \
     sentinance/web=REGISTRY/sentinance-web:TAG
   ```
2. **Host names** in `overlays/production/config.yaml` and `ingress.yaml`. Keep
   `api` in `SENTINANCE_ALLOWED_HOSTS`: the web pods and the probes use it.
3. **The Secret**, created outside Git. Use a password that needs no URL
   escaping, such as hex. `GEMINI_API_KEY` and `GROQ_API_KEY` are optional.
   ```bash
   kubectl create namespace sentinance
   kubectl -n sentinance create secret generic sentinance-secrets \
     --from-literal=POSTGRES_PASSWORD="$(openssl rand -hex 24)" \
     --from-literal=JWT_SECRET="$(openssl rand -hex 32)"
   ```
4. **An ingress controller and TLS.** The Ingress uses the default
   IngressClass and no vendor annotations. The community ingress-nginx
   controller [was retired in March 2026](https://kubernetes.io/blog/2025/11/11/ingress-nginx-retirement/),
   so pick a maintained one. Label its namespace, or the network policies drop
   its traffic:
   ```bash
   kubectl label namespace YOUR-INGRESS-NAMESPACE sentinance.io/edge=true
   ```
   Then follow the [proxy trust checklist](../../docs/SECURITY_PROXY_DEPLOYMENT.md).

Then run `./deploy.sh production`.

## Adding a workload

The namespace drops traffic by default. A pod that needs PostgreSQL carries
`sentinance.io/access-postgres: "true"`, and likewise for `redis`, `kafka`,
`qdrant`, `api` and `web`. `tests/test_manifests.py` fails if a workload is
configured with a host it has no label for.
