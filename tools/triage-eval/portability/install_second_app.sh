#!/usr/bin/env bash
# Timed install of everything a portability run needs on an app this repo never prepared:
# a plain kind cluster, the frozen kube-prometheus-stack from this repo, and a third-party
# microservices app applied from its own release manifest, unmodified.
#
# Every step is appended to $INSTALL_LOG as one JSON line with its duration and exit code, so
# "what did the install cost" is read from the log, not remembered. Nothing here knows about
# AIOpsLab: no AIOPSLAB_HOME, no kind config from that clone, no app-specific patches.
#
# Usage:
#   bash tools/triage-eval/portability/install_second_app.sh
# Env:
#   CLUSTER_NAME   default: portability
#   APP_NAMESPACE  default: boutique
#   APP_MANIFEST   default: Online Boutique v0.10.2 release manifest (pinned tag)
#   INSTALL_LOG    default: ./portability-install.jsonl
set -euo pipefail

CLUSTER_NAME="${CLUSTER_NAME:-portability}"
APP_NAMESPACE="${APP_NAMESPACE:-boutique}"
APP_MANIFEST="${APP_MANIFEST:-https://raw.githubusercontent.com/GoogleCloudPlatform/microservices-demo/v0.10.2/release/kubernetes-manifests.yaml}"
INSTALL_LOG="${INSTALL_LOG:-$PWD/portability-install.jsonl}"
APP_READY_TIMEOUT="${APP_READY_TIMEOUT:-900s}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SETUP_CLUSTER="$SCRIPT_DIR/../setup_cluster.sh"

for bin in kind docker kubectl helm python3; do
  command -v "$bin" >/dev/null 2>&1 || { echo "error: '$bin' is not on PATH" >&2; exit 1; }
done

step() {
  local name="$1"; shift
  local started ended rc=0
  started="$(date +%s)"
  echo "[install] $name: start" >&2
  "$@" >&2 || rc=$?
  ended="$(date +%s)"
  printf '{"step":"%s","started_at":%s,"seconds":%s,"exit_code":%s}\n' \
    "$name" "$started" "$((ended - started))" "$rc" >> "$INSTALL_LOG"
  echo "[install] $name: exit=$rc seconds=$((ended - started))" >&2
  return "$rc"
}

create_cluster() {
  if kind get clusters 2>/dev/null | grep -qx "$CLUSTER_NAME"; then
    echo "cluster '$CLUSTER_NAME' already exists" >&2
    return 0
  fi
  kind create cluster --name "$CLUSTER_NAME" --wait 120s
}

monitoring() {
  kubectl config use-context "kind-$CLUSTER_NAME" >/dev/null
  CLUSTER_NAME="$CLUSTER_NAME" KPS_INSTALL=1 bash "$SETUP_CLUSTER"
}

deploy_app() {
  kubectl create namespace "$APP_NAMESPACE" --dry-run=client -o yaml | kubectl apply -f -
  kubectl apply -n "$APP_NAMESPACE" -f "$APP_MANIFEST"
}

wait_app() {
  kubectl wait -n "$APP_NAMESPACE" --for=condition=Available deployment --all --timeout="$APP_READY_TIMEOUT"
}

: > "$INSTALL_LOG"
step create_cluster create_cluster
step monitoring monitoring
step deploy_app deploy_app
step wait_app wait_app

python3 - "$INSTALL_LOG" <<'PY'
import json, sys
steps = [json.loads(line) for line in open(sys.argv[1])]
print(json.dumps({"total_seconds": sum(s["seconds"] for s in steps), "steps": {s["step"]: s["seconds"] for s in steps}}, indent=2))
PY
