#!/usr/bin/env bash
# The autoscalers need metrics-server, which kind does not include.
set -euo pipefail
version=v0.8.0
sha256=ff64d1a13b9ac3b0635f0dd985815fb44c23eed4706c04e5db1daadf6bc0a83b
manifest="$(mktemp)"
trap 'rm -f "$manifest"' EXIT
curl -fsSL --retry 3 -o "$manifest" \
  "https://github.com/kubernetes-sigs/metrics-server/releases/download/${version}/components.yaml"
echo "${sha256}  ${manifest}" | sha256sum -c - > /dev/null
# kind's kubelet serves a self-signed certificate. Never use this flag elsewhere.
awk '{print} /- --metric-resolution=15s/ {sub(/- .*/, "- --kubelet-insecure-tls"); print}' \
  "$manifest" | kubectl apply -f -
