#!/usr/bin/env bash
# Deploy an overlay and wait until it really works.
#
#   ./deploy.sh kind
#   ./deploy.sh production
#
# Uses the current kubectl context. Exits non-zero, with diagnostics, if any
# job or rollout does not finish.
set -euo pipefail

overlay="${1:?usage: deploy.sh <overlay>, e.g. kind or production}"
dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/overlays/${overlay}"
ns=sentinance
[[ -f "$dir/kustomization.yaml" ]] || { echo "no overlay at $dir" >&2; exit 2; }

diagnose() {
  echo "::: deployment failed, cluster state follows" >&2
  kubectl -n "$ns" get pods -o wide >&2 || true
  kubectl -n "$ns" get events --field-selector type=Warning --sort-by=.lastTimestamp 2>/dev/null | tail -25 >&2 || true
  for pod in $(kubectl -n "$ns" get pods --no-headers 2>/dev/null \
      | awk '{split($2, r, "/"); if ($3 != "Completed" && (r[1] != r[2] || $4 > 0)) print $1}'); do
    echo "--- $pod" >&2
    kubectl -n "$ns" logs "$pod" --all-containers --tail=25 >&2 || true
    kubectl -n "$ns" logs "$pod" --previous --tail=25 >&2 2>/dev/null || true
  done
}
trap diagnose ERR

# A finished Job is immutable, so a new image tag needs a new Job. Both are
# idempotent. The schema gate in the API pods waits for the migration.
kubectl -n "$ns" delete job db-migrate kafka-topics --ignore-not-found --wait=true

kubectl apply -k "$dir"

for store in postgres kafka qdrant; do
  kubectl -n "$ns" rollout status "statefulset/$store" --timeout=300s
done
kubectl -n "$ns" wait --for=condition=complete job/db-migrate job/kafka-topics --timeout=300s
for app in redis api price-ledger web; do
  kubectl -n "$ns" rollout status "deployment/$app" --timeout=300s
done

kubectl -n "$ns" get pods,svc,hpa
