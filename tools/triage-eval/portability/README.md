# Portability: running on an app this repo did not prepare

Everything else in this repository measures on HotelReservation, deployed and torn down by
AIOpsLab. This directory answers a narrower question first: do fault injection and alert
detection work on an application that is already running, that the harness did not deploy, and
that it is not allowed to delete?

## What runs

`scenarios/run_portability.py` takes a namespace and one deployment and produces one JSON file:

1. **Quiet control.** Nothing is injected for 10 minutes. No alert may fire in the namespace.
2. **Benign-change control.** The deployment is restarted, a normal rollout and not a fault, and
   watched for 5 minutes. No alert may fire. A rule that pages on every deploy fails here.
3. **Faults.** Each family in `adapters/generic_faults.py` is injected once. The app must read
   settled before every injection, alerts are scoped to the namespace, and recovery is read back.

| family | what it does to the deployment |
|---|---|
| `unschedulable_pod` | nodeSelector pins a node that does not exist |
| `bad_command` | the first container's command is a binary that is not in the image |
| `bad_image` | the first container's image points at a registry that cannot resolve |

Each fault lands as a new revision of the same deployment and is recovered with
`kubectl rollout undo` to the revision recorded before the patch. The injector never creates or
deletes anything, and `cleanup()` only undoes a fault it left active.

A fourth family is **silent**: the pods stay ready and the app is degraded anyway. It needs a
deployment with a `host:port` env var, so it runs only when named in `--families`.

| family | what it does to the deployment |
|---|---|
| `bad_dependency_address` | the first `host:port` env var points at a host that cannot resolve, same port |

If the pods do not stay ready after the patch, the injection is recorded as an error, not as a
verdict. The record also says whether they were still ready right before recovery
(`ready_before_recovery`). Ready pods do not prove the app is degraded: check that separately.

The run passes when both controls stayed quiet and every fault was injected, got a verdict and
was recovered. A fault that no rule caught is a finding about the rules, not a failed run.

## Install and run

```bash
bash tools/triage-eval/portability/install_second_app.sh        # kind + monitoring + the app, timed

kubectl -n monitoring port-forward svc/sslm-kube-prometheus-alertmanager 19093:9093 &
kubectl -n monitoring port-forward svc/sslm-kube-prometheus-prometheus 19090:9090 &

cd tools/triage-eval
python scenarios/run_portability.py --namespace boutique --deployment productcatalogservice \
    --alertmanager-url http://127.0.0.1:19093 --prometheus-url http://127.0.0.1:19090 \
    --out portability.json
```

The install script needs no AIOpsLab clone. It writes one JSON line per step with its duration.
On a cluster that already has the app and a Prometheus with kube-state-metrics, skip it and point
the two URLs at the existing stack.

## On EKS

`eks_run.sh` does the whole run on a fresh EKS cluster: create it with eksctl, install the same
pinned kube-prometheus-stack and the same Online Boutique manifest, run `run_portability.py`
through port-forwards, save the evidence, delete the cluster. The only variable against the kind
runs is the cluster.

```bash
AWS_PROFILE=<profile> bash tools/triage-eval/portability/eks_run.sh
```

It needs `aws`, `eksctl`, `kubectl`, `helm`, `curl` and the Python requirements of this directory.

- **The cluster is deleted on every exit**: success, a failed step, Ctrl-C, or the time limit
  (`MAX_MINUTES`, default 120). A failed delete prints the manual command and exits non-zero.
  `KEEP_CLUSTER=1` is the only way to leave it up.
- **One cluster at a time.** The cluster is tagged `purpose=sre-triage-eval-portability` and the
  run refuses to start while one with that tag exists in the region.
- **The operator's kubeconfig is not touched.** The cluster's kubeconfig goes into the output
  directory.
- **Defaults**: `us-east-2`, two `m6i.large` nodes (not burstable, so CPU credits do not add
  throttling noise), the newest Kubernetes version EKS lists in standard support. All of them can
  be changed by env, see the header of the script. An explicit `K8S_VERSION` that EKS no longer
  creates is refused at preflight.
- **A create that fails before the control plane exists** (old version, quota) leaves eksctl's
  CloudFormation stacks behind, and `eksctl delete cluster` answers 404 for them. The teardown
  deletes those stacks instead, after waiting for any rollback to settle.
- **Use a current eksctl.** The first attempt, with eksctl 0.187 from the retired
  `weaveworks/tap`, asked for Kubernetes 1.30, which EKS rejects. Install it from homebrew-core.

- **A fault that raises no alert needs an outside read.** `PROBE_SERVICE=frontend:80` reads that
  service through the API server proxy every `PROBE_SECONDS` (default 30) for the whole run and
  writes `service-probe.log`, one line per read: `answer=ok|fail` and the ready replicas of the
  deployment under test. It is off by default. The silent fault run is one command:

  ```bash
  AWS_PROFILE=<profile> APP_DEPLOYMENT=frontend PROBE_SERVICE=frontend:80 \
    RUN_ARGS="--families bad_dependency_address" bash tools/triage-eval/portability/eks_run.sh
  ```

Output, in `OUT_DIR` (default `./portability-eks-<timestamp>`): `install.jsonl` with one line
per step including `delete_cluster`, `eksctl-cluster.yaml`, `cluster.txt` (versions and nodes),
`portability.json`, `run.log` and `summary.json`. The cost in `summary.json` is wall clock times
on-demand list prices (control plane plus nodes), an estimate. The bill is the real number. For
a hard cap, set an AWS Budget on the account before the first run, the script does not create one.

The values file is unchanged. It already disables `KubeSchedulerDown` and
`KubeControllerManagerDown`, whose targets EKS does not expose either.

## First run: Online Boutique, 2026-12-04

Target: [Online Boutique](https://github.com/GoogleCloudPlatform/microservices-demo) v0.10.2,
applied from its own release manifest without changes, deployment `productcatalogservice` (one
replica). Cluster: kind v0.32.0, Kubernetes v1.36.1, arm64, on a laptop. Alert rules: the frozen
set in `kube-prometheus-stack/`, unchanged. Raw files are in
[`evidence/online-boutique-20261204/`](evidence/online-boutique-20261204/).

**Install: 276 seconds**, no manual step.

| step | seconds |
|---|---|
| create the kind cluster | 59 |
| kube-prometheus-stack and the symptom rules | 64 |
| apply the app manifest | 2 |
| wait until every deployment is Available | 151 |

**Runs:** three in a row on the same cluster, nothing reinstalled between them.

| step | run 1 | run 2 | run 3 |
|---|---|---|---|
| quiet control, 600 s | quiet | quiet | quiet |
| benign restart, 300 s | quiet | alerted: `InfoInhibitor` only | quiet |
| `bad_command` | KubePodNotReady, 150 s | KubePodNotReady, 152 s | KubePodNotReady, 152 s |
| `bad_image` | KubePodNotReady, 151 s | KubePodNotReady, 152 s | KubePodNotReady, 152 s |
| `unschedulable_pod` | KubePodNotReady, 136 s | KubePodNotReady, 166 s | KubePodNotReady, 155 s |
| every fault recovered by `rollout undo` | yes | yes | yes |
| wall clock | 36 min | 35 min | 36 min |

After each run the deployment was back on `RollingUpdate` with one ready replica.

**What run 2 found.** The benign restart was scored "alerted", and the only alert was
`InfoInhibitor`. That is a kube-prometheus meta-alert with severity `none`: it fires whenever an
info-severity alert is pending or firing in a namespace, and exists to drive inhibition, not to
notify anyone. Here the restarted pod was CPU-throttled while starting, `CPUThrottlingHigh`
(info) went pending, and `InfoInhibitor` fired. The observation code only dropped `Watchdog`.
HotelReservation sets no CPU limits, so the lab never saw this. The same gap could have scored a
fault "detected" on `InfoInhibitor` alone. It did not in runs 1 and 2: every detection there
names `KubePodNotReady`.

The runner now wraps the alert gateway in `MetaAlertFilter`, which drops `InfoInhibitor` from
firing reads and writes every alert it dropped to `ignored_alerts` in the output. This rule was
added after seeing run 2, so run 2 stays in the evidence as it was scored, and run 3 is the first
run under the rule.
In run 3 `InfoInhibitor` did not fire, so the filter dropped nothing there: the rule is
covered by its unit tests, not yet by a live run.

**Code that had to change to run on a second app:** the injector (the existing one deploys and
deletes the app through AIOpsLab) and the meta-alert filter above. The settle gate, the
namespace scoping and the detection loop (`run_r1a`) ran as they are.

## Silent fault run: Online Boutique, 2026-12-05

Same app and rules, fresh kind cluster, deployment `frontend`, one run with
`--families bad_dependency_address` (it broke `PRODUCT_CATALOG_SERVICE_ADDR`). Raw files are in
[`evidence/online-boutique-20261205-silent/`](evidence/online-boutique-20261205-silent/).

| step | result |
|---|---|
| quiet control, 600 s | quiet |
| benign restart, 300 s | quiet |
| `bad_dependency_address`, 600 s | **not detected**, no alert in the namespace |
| pod ready right before recovery | yes |
| recovered by `rollout undo` | yes |

`frontend-probe.log` reads the home page through the API server proxy every 30 s, outside the
runner. It answered before the injection, failed for the whole watch (an HTTP 500 while the pod
was ready, except while the pod was being replaced) and answered again after recovery. So the
loaded rules miss a broken home page. This is one injection on one app, not a detection rate.

## EKS run: Online Boutique, 2026-12-05

Same app, same pinned kube-prometheus-stack values and frozen rules, same three families on
`productcatalogservice`. Only the cluster changed: EKS 1.37 in `us-east-2`, two `m6i.large`
nodes, created and deleted by `eks_run.sh`. Raw files are in
[`evidence/online-boutique-eks-20261205/`](evidence/online-boutique-eks-20261205/).

**Wall clock: 67 min, no manual step.** Estimated cost US$0.33 (list prices times wall clock).

| step | seconds |
|---|---|
| create the cluster (eksctl) | 890 |
| kube-prometheus-stack and the symptom rules | 100 |
| apply the app manifest and wait until Available | 58 |
| run | 2141 |
| delete the cluster | 843 |

| step | result |
|---|---|
| quiet control, 600 s | quiet |
| benign restart, 300 s | quiet |
| `bad_command` | KubePodCrashLooping and KubePodNotReady, 159 s |
| `bad_image` | KubePodNotReady, 144 s |
| `unschedulable_pod` | KubePodNotReady, 144 s |
| every fault recovered by `rollout undo` | yes |

Same verdicts as kind, alert times within 10 s of the kind runs. Two differences:

- `bad_command` also raised `KubePodCrashLooping` here. On kind only `KubePodNotReady` was
  observed. The settle gate before `bad_image` then waited about five
  minutes for that alert to clear, so it held as designed.
- `InfoInhibitor` fired during the settle before the quiet control and was gone before the
  watch started. `ignored_alerts` is empty, so the meta-alert filter still has no live drop.

The first attempt failed before the control plane existed: eksctl 0.187 asked for Kubernetes
1.30, which EKS no longer creates. It cost nothing and is not in the evidence. The preflight
now picks the version from the EKS API (see "On EKS" above).

## EKS silent fault run: Online Boutique, 2026-12-05

The silent fault from the kind run, on a second fresh EKS cluster (1.37, two `m6i.large`):
deployment `frontend`, `--families bad_dependency_address`. Raw files are in
[`evidence/online-boutique-eks-20261205-silent/`](evidence/online-boutique-eks-20261205-silent/).

| step | result |
|---|---|
| quiet control, 600 s | quiet |
| benign restart, 300 s | quiet |
| `bad_dependency_address`, 600 s | **not detected**, no alert in the namespace |
| pod ready right before recovery | yes |
| recovered by `rollout undo` | yes |

Same result as kind. `frontend-probe.log` reads the home page through the API server proxy
every 30 s, outside the runner (a loose script on that day, `PROBE_SERVICE` now does the same
and writes `answer=` where this log says `home=`): it answered for the 20 minutes before the injection, failed on
all 19 reads after it (18 with the pod ready, the last one while the pod was being replaced
by the recovery) and answered again after recovery. 60 min wall
clock, estimated US$0.29.

## What this does not show

- **Two symptoms.** Pods not ready (three families) and ready pods with a broken dependency
  address. A dependency that answers slowly is still not in the generic set.
- **One injection per family, one deployment, one replica.** This is a can-it-run check, not an
  admission run and not a detection rate.
- **One managed provider, one run per fault set.** EKS ran once with the pinned-app families
  and once with the silent fault. GKE and AKS did not run.
- **No notification delivery.** Detection is read from Alertmanager's API. Whether the
  notification reaches a receiver is not measured in this run.
- **No rule comparison.** The run measures the rules that are loaded. Comparing a current rule
  with a candidate rule on the same faults is not implemented.
- **No agent.** No model triaged these alerts. The fault table and the scorer still only know
  the HotelReservation cause classes.
