#!/usr/bin/env bash
# One portability run on a fresh EKS cluster, end to end: create the cluster, install the frozen
# kube-prometheus-stack and Online Boutique, run scenarios/run_portability.py, save the evidence,
# delete the cluster.
#
# The cluster is deleted on every exit path: success, a failed step, Ctrl-C, or the MAX_MINUTES
# watchdog. KEEP_CLUSTER=1 is the only way to leave it up. If the delete itself fails the script
# prints the manual command and exits non-zero, so a cluster still billing is never silent.
#
# Only one cluster from this script may exist per region: clusters carry the tag
# purpose=sre-triage-eval-portability and the run refuses to start if one is already there.
#
# Every step is appended to $OUT_DIR/install.jsonl with its duration and exit code, the same
# format as install_second_app.sh, so the cost of the run is read from the log.
#
# Usage:
#   AWS_PROFILE=<profile> bash tools/triage-eval/portability/eks_run.sh
# Env:
#   AWS_PROFILE       required, no default: the account the credit is on is chosen on purpose
#   AWS_REGION        default: us-east-2
#   CLUSTER_NAME      default: sre-eval-portability
#   K8S_VERSION       default: the newest version EKS lists in standard support, read from the API
#                     at preflight (an old eksctl default can be a version EKS no longer creates)
#   NODE_TYPE         default: m6i.large (not burstable: CPU credits would add throttling noise)
#   NODE_COUNT        default: 2
#   NODE_HOURLY_USD   default: 0.096, on-demand price of NODE_TYPE, only for the cost estimate
#   MAX_MINUTES       default: 120, the run is stopped and the cluster deleted after this
#   WATCHDOG_SECONDS  default: MAX_MINUTES*60, the same limit in seconds
#   KEEP_CLUSTER      default: 0
#   APP_NAMESPACE     default: boutique
#   APP_DEPLOYMENT    default: productcatalogservice
#   APP_MANIFEST      default: Online Boutique v0.10.2 release manifest (pinned tag)
#   OUT_DIR           default: ./portability-eks-<UTC timestamp>
#   RUN_ARGS          extra arguments passed to run_portability.py, word-split
#   PROBE_SERVICE     default: empty, no probe. "<service>:<port>" in APP_NAMESPACE, e.g. frontend:80:
#                     the service is read through the API server proxy for the whole run, outside
#                     the runner, into $OUT_DIR/service-probe.log. A fault that raises no alert
#                     needs this to show the app was broken at all.
#   PROBE_PATH        default: /
#   PROBE_SECONDS     default: 30, pause between two reads
set -euo pipefail

: "${AWS_PROFILE:?set AWS_PROFILE to the account this run should bill}"
export AWS_PROFILE
AWS_REGION="${AWS_REGION:-us-east-2}"
export AWS_REGION
CLUSTER_NAME="${CLUSTER_NAME:-sre-eval-portability}"
K8S_VERSION="${K8S_VERSION:-}"
NODE_TYPE="${NODE_TYPE:-m6i.large}"
NODE_COUNT="${NODE_COUNT:-2}"
NODE_HOURLY_USD="${NODE_HOURLY_USD:-0.096}"
MAX_MINUTES="${MAX_MINUTES:-120}"
WATCHDOG_SECONDS="${WATCHDOG_SECONDS:-$(( MAX_MINUTES * 60 ))}"
KEEP_CLUSTER="${KEEP_CLUSTER:-0}"
APP_NAMESPACE="${APP_NAMESPACE:-boutique}"
APP_DEPLOYMENT="${APP_DEPLOYMENT:-productcatalogservice}"
APP_MANIFEST="${APP_MANIFEST:-https://raw.githubusercontent.com/GoogleCloudPlatform/microservices-demo/v0.10.2/release/kubernetes-manifests.yaml}"
APP_READY_TIMEOUT="${APP_READY_TIMEOUT:-900s}"
OUT_DIR="${OUT_DIR:-$PWD/portability-eks-$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_ARGS="${RUN_ARGS:-}"
PROBE_SERVICE="${PROBE_SERVICE:-}"
PROBE_PATH="${PROBE_PATH:-/}"
PROBE_SECONDS="${PROBE_SECONDS:-30}"

TAG_KEY="purpose"
TAG_VALUE="sre-triage-eval-portability"
EKS_HOURLY_USD="0.10"
# Must match KPS_CHART_VERSION in setup_cluster.sh (a test checks it): same chart as the kind runs.
KPS_CHART_VERSION="91.4.1"
KPS_NAMESPACE="monitoring"
KPS_RELEASE="sslm-kube-prometheus"
AM_PORT="${AM_PORT:-19093}"
PROM_PORT="${PROM_PORT:-19090}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRIAGE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
KPS_VALUES="$TRIAGE_DIR/kube-prometheus-stack/values.yaml"
KPS_RULES="$TRIAGE_DIR/kube-prometheus-stack/rules/symptom-alerts.yaml"

for bin in aws eksctl kubectl helm python3 curl pgrep; do
  command -v "$bin" >/dev/null 2>&1 || { echo "error: '$bin' is not on PATH" >&2; exit 1; }
done

mkdir -p "$OUT_DIR"
INSTALL_LOG="$OUT_DIR/install.jsonl"
: > "$INSTALL_LOG"
# Kept out of ~/.kube/config so the run never changes the operator's current context.
export KUBECONFIG="$OUT_DIR/kubeconfig"

CREATED=0
CHILD=""
WATCHDOG=""
PORT_FORWARDS=()
PROBE=""
RUN_STARTED="$(date +%s)"

log() { echo "[eks-run] $*" >&2; }

kill_tree() {
  local pid="$1" kid
  for kid in $(pgrep -P "$pid" 2>/dev/null); do kill_tree "$kid"; done
  kill -TERM "$pid" 2>/dev/null || true
}

record() {
  printf '{"step":"%s","started_at":%s,"seconds":%s,"exit_code":%s}\n' "$1" "$2" "$3" "$4" >> "$INSTALL_LOG"
}

# The step runs in the background and the shell waits on it, so a TERM from the watchdog or a
# Ctrl-C is handled right away instead of after the step finishes.
step() {
  local name="$1"; shift
  local started rc=0
  started="$(date +%s)"
  log "$name: start"
  "$@" >&2 &
  CHILD=$!
  wait "$CHILD" || rc=$?
  CHILD=""
  record "$name" "$started" "$(( $(date +%s) - started ))" "$rc"
  log "$name: exit=$rc seconds=$(( $(date +%s) - started ))"
  return "$rc"
}

teardown() {
  local rc=$?
  trap - EXIT INT TERM
  [[ -n "$WATCHDOG" ]] && kill_tree "$WATCHDOG"
  [[ -n "$CHILD" ]] && kill_tree "$CHILD"
  for pid in "${PORT_FORWARDS[@]}"; do kill "$pid" 2>/dev/null || true; done
  [[ -n "$PROBE" ]] && kill_tree "$PROBE"

  if [[ "$CREATED" == "1" ]]; then
    if [[ "$KEEP_CLUSTER" == "1" ]]; then
      log "KEEP_CLUSTER=1: cluster '$CLUSTER_NAME' is still up and billing. Delete it with:"
      log "  eksctl delete cluster --name $CLUSTER_NAME --region $AWS_REGION --wait"
    else
      local started del_rc=0
      started="$(date +%s)"
      log "delete_cluster: start"
      if cluster_exists; then
        eksctl delete cluster --name "$CLUSTER_NAME" --region "$AWS_REGION" --wait \
          --disable-nodegroup-eviction >&2 || del_rc=$?
      else
        # A create that fails before the control plane exists (bad version, quota) leaves the
        # eksctl CloudFormation stacks behind, and eksctl delete cluster refuses with 404.
        log "no cluster '$CLUSTER_NAME' found, removing leftover eksctl stacks"
        delete_leftover_stacks || del_rc=$?
      fi
      record delete_cluster "$started" "$(( $(date +%s) - started ))" "$del_rc"
      log "delete_cluster: exit=$del_rc seconds=$(( $(date +%s) - started ))"
      if [[ "$del_rc" != "0" ]]; then
        log "ERROR: cluster delete failed, '$CLUSTER_NAME' may still be billing. Run by hand:"
        log "  AWS_PROFILE=$AWS_PROFILE eksctl delete cluster --name $CLUSTER_NAME --region $AWS_REGION --wait"
        log "  and check for CloudFormation stacks named eksctl-$CLUSTER_NAME-* in $AWS_REGION"
        [[ "$rc" == "0" ]] && rc=1
      fi
    fi
  fi

  summarize
  exit "$rc"
}

on_signal() {
  log "stopping on signal"
  exit 143
}

summarize() {
  python3 - "$INSTALL_LOG" "$RUN_STARTED" "$NODE_COUNT" "$NODE_HOURLY_USD" "$EKS_HOURLY_USD" \
    "$OUT_DIR/summary.json" <<'PY' >&2 || true
import json, sys, time
log, started, nodes, node_usd, eks_usd, out = sys.argv[1:]
steps = [json.loads(line) for line in open(log) if line.strip()]
wall = int(time.time()) - int(started)
hours = wall / 3600
summary = {
    "wall_clock_seconds": wall,
    "steps": {s["step"]: {"seconds": s["seconds"], "exit_code": s["exit_code"]} for s in steps},
    "estimated_cost_usd": round(hours * (float(eks_usd) + int(nodes) * float(node_usd)), 2),
    "cost_note": "on-demand list prices times wall clock, an estimate; the bill is the source of truth",
}
json.dump(summary, open(out, "w"), indent=2)
print(json.dumps(summary, indent=2))
PY
}

cluster_exists() {
  aws eks describe-cluster --region "$AWS_REGION" --name "$CLUSTER_NAME" \
    --query cluster.status --output text >/dev/null 2>&1
}

leftover_stacks() {
  aws cloudformation list-stacks --region "$AWS_REGION" \
    --stack-status-filter CREATE_IN_PROGRESS CREATE_FAILED CREATE_COMPLETE ROLLBACK_IN_PROGRESS \
      ROLLBACK_FAILED ROLLBACK_COMPLETE DELETE_IN_PROGRESS DELETE_FAILED UPDATE_COMPLETE \
      UPDATE_ROLLBACK_COMPLETE \
    --query "StackSummaries[?starts_with(StackName, 'eksctl-$CLUSTER_NAME-')].StackName" --output text
}

# Waits for each stack to leave its *_IN_PROGRESS state, then deletes it and waits for the delete.
delete_leftover_stacks() {
  local stack status tries
  for stack in $(leftover_stacks); do
    [[ "$stack" == "None" ]] && continue
    for (( tries = 0; tries < 120; tries++ )); do
      status="$(aws cloudformation describe-stacks --region "$AWS_REGION" --stack-name "$stack" \
        --query 'Stacks[0].StackStatus' --output text 2>/dev/null)" || status="GONE"
      [[ "$status" == *_IN_PROGRESS && "$status" != "DELETE_IN_PROGRESS" ]] || break
      sleep "${STACK_POLL_SECONDS:-15}"
    done
    [[ "$status" == "GONE" ]] && continue
    log "deleting stack $stack ($status)"
    aws cloudformation delete-stack --region "$AWS_REGION" --stack-name "$stack" || return 1
    aws cloudformation wait stack-delete-complete --region "$AWS_REGION" --stack-name "$stack" || return 1
  done
}

# Picks the newest version EKS lists in standard support, or checks that an explicit
# K8S_VERSION is still one EKS creates, so a stale eksctl default fails here and not
# a minute into a CloudFormation rollback.
resolve_k8s_version() {
  local supported
  supported="$(aws eks describe-cluster-versions --region "$AWS_REGION" \
    --query 'clusterVersions[?status==`STANDARD_SUPPORT` || status==`EXTENDED_SUPPORT`].clusterVersion' \
    --output text 2>/dev/null)" || supported=""
  if [[ -z "$supported" || "$supported" == "None" ]]; then
    if [[ -n "$K8S_VERSION" ]]; then
      log "could not read supported versions from EKS, using K8S_VERSION=$K8S_VERSION as given"
      return 0
    fi
    echo "error: could not read the supported Kubernetes versions from EKS; set K8S_VERSION" >&2
    return 1
  fi
  if [[ -z "$K8S_VERSION" ]]; then
    K8S_VERSION="$(aws eks describe-cluster-versions --region "$AWS_REGION" \
      --query 'clusterVersions[?status==`STANDARD_SUPPORT`].clusterVersion' --output text \
      | tr '\t ' '\n\n' | grep -E '^[0-9]+\.[0-9]+$' | sort -t. -k1,1n -k2,2n | tail -1)"
    [[ -n "$K8S_VERSION" ]] || { echo "error: EKS lists no version in standard support" >&2; return 1; }
    log "kubernetes version: $K8S_VERSION (newest in standard support)"
    return 0
  fi
  if ! tr '\t ' '\n\n' <<<"$supported" | grep -qx "$K8S_VERSION"; then
    echo "error: K8S_VERSION=$K8S_VERSION is not a version EKS creates now (supported: $supported)" >&2
    return 1
  fi
}

refuse_if_cluster_exists() {
  local name tag
  for name in $(aws eks list-clusters --region "$AWS_REGION" --query 'clusters[]' --output text); do
    tag="$(aws eks describe-cluster --region "$AWS_REGION" --name "$name" \
      --query "cluster.tags.\"$TAG_KEY\"" --output text)"
    if [[ "$tag" == "$TAG_VALUE" || "$name" == "$CLUSTER_NAME" ]]; then
      echo "error: cluster '$name' from a previous run already exists in $AWS_REGION. Delete it first:" >&2
      echo "  eksctl delete cluster --name $name --region $AWS_REGION --wait" >&2
      return 1
    fi
  done
}

write_cluster_config() {
  {
    echo "apiVersion: eksctl.io/v1alpha5"
    echo "kind: ClusterConfig"
    echo "metadata:"
    echo "  name: $CLUSTER_NAME"
    echo "  region: $AWS_REGION"
    [[ -n "$K8S_VERSION" ]] && echo "  version: \"$K8S_VERSION\""
    echo "  tags:"
    echo "    $TAG_KEY: $TAG_VALUE"
    echo "managedNodeGroups:"
    echo "  - name: workers"
    echo "    instanceType: $NODE_TYPE"
    echo "    desiredCapacity: $NODE_COUNT"
    echo "    minSize: $NODE_COUNT"
    echo "    maxSize: $NODE_COUNT"
    echo "    tags:"
    echo "      $TAG_KEY: $TAG_VALUE"
  } > "$OUT_DIR/eksctl-cluster.yaml"
}

create_cluster() {
  eksctl create cluster -f "$OUT_DIR/eksctl-cluster.yaml" --kubeconfig "$KUBECONFIG"
}

cluster_facts() {
  {
    kubectl version
    echo
    kubectl get nodes -o wide
  } > "$OUT_DIR/cluster.txt"
}

monitoring() {
  helm repo add prometheus-community https://prometheus-community.github.io/helm-charts >/dev/null 2>&1 || true
  helm repo update prometheus-community >/dev/null
  kubectl create namespace "$KPS_NAMESPACE" --dry-run=client -o yaml | kubectl apply -f -
  helm upgrade --install "$KPS_RELEASE" prometheus-community/kube-prometheus-stack \
    --version "$KPS_CHART_VERSION" --namespace "$KPS_NAMESPACE" --values "$KPS_VALUES" \
    --wait --timeout 10m
  kubectl apply -n "$KPS_NAMESPACE" -f "$KPS_RULES"
}

deploy_app() {
  kubectl create namespace "$APP_NAMESPACE" --dry-run=client -o yaml | kubectl apply -f -
  kubectl apply -n "$APP_NAMESPACE" -f "$APP_MANIFEST"
}

wait_app() {
  kubectl wait -n "$APP_NAMESPACE" --for=condition=Available deployment --all --timeout="$APP_READY_TIMEOUT"
}

port_forward() {
  kubectl -n "$KPS_NAMESPACE" port-forward "svc/$KPS_RELEASE-alertmanager" "$AM_PORT:9093" \
    > "$OUT_DIR/port-forward-alertmanager.log" 2>&1 &
  PORT_FORWARDS+=("$!")
  kubectl -n "$KPS_NAMESPACE" port-forward "svc/$KPS_RELEASE-prometheus" "$PROM_PORT:9090" \
    > "$OUT_DIR/port-forward-prometheus.log" 2>&1 &
  PORT_FORWARDS+=("$!")
  local i
  for i in $(seq 1 30); do
    if curl -fsS "http://127.0.0.1:$AM_PORT/-/ready" >/dev/null 2>&1 \
      && curl -fsS "http://127.0.0.1:$PROM_PORT/-/ready" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  log "port-forwards never became ready"
  return 1
}

# One line per read: whether the service answered and how many replicas of the deployment under
# test were ready at that moment. "fail" with ready replicas is the silent fault.
service_probe() {
  local answer ready
  while true; do
    if kubectl get --raw "/api/v1/namespaces/$APP_NAMESPACE/services/$PROBE_SERVICE/proxy$PROBE_PATH" \
      --request-timeout=15s >/dev/null 2>&1; then answer=ok; else answer=fail; fi
    ready="$(kubectl -n "$APP_NAMESPACE" get deployment "$APP_DEPLOYMENT" \
      -o jsonpath='{.status.readyReplicas}' 2>/dev/null)" || ready=""
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) answer=$answer ready=${ready:-0}" >> "$OUT_DIR/service-probe.log"
    sleep "$PROBE_SECONDS"
  done
}

run_portability() {
  # shellcheck disable=SC2086
  (cd "$TRIAGE_DIR" && python3 scenarios/run_portability.py \
    --namespace "$APP_NAMESPACE" --deployment "$APP_DEPLOYMENT" \
    --alertmanager-url "http://127.0.0.1:$AM_PORT" --prometheus-url "http://127.0.0.1:$PROM_PORT" \
    --out "$OUT_DIR/portability.json" $RUN_ARGS) 2>&1 | tee "$OUT_DIR/run.log"
  return "${PIPESTATUS[0]}"
}

trap teardown EXIT
trap on_signal INT TERM

( sleep "$WATCHDOG_SECONDS"; echo "[eks-run] time limit of ${WATCHDOG_SECONDS}s reached" >&2; kill -TERM $$ ) &
WATCHDOG=$!

ACCOUNT="$(aws sts get-caller-identity --query Account --output text)"
log "account: $ACCOUNT, region: $AWS_REGION, out: $OUT_DIR"
step preflight refuse_if_cluster_exists
resolve_k8s_version
write_cluster_config
# Set before the create: a create that fails halfway still leaves stacks that cost money.
CREATED=1
step create_cluster create_cluster
step cluster_facts cluster_facts
step monitoring monitoring
step deploy_app deploy_app
step wait_app wait_app
port_forward
if [[ -n "$PROBE_SERVICE" ]]; then
  log "probing service $PROBE_SERVICE every ${PROBE_SECONDS}s"
  service_probe &
  PROBE=$!
fi
step run_portability run_portability
log "evidence in $OUT_DIR"
