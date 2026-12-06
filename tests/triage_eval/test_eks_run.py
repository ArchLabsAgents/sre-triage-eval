"""portability/eks_run.sh creates a billed EKS cluster, so the property that matters most is that
it deletes it on every exit path. The real script runs in a sandbox with aws, eksctl, kubectl,
helm and curl stubbed on PATH and run_portability.py replaced by a stub."""

import json
import os
import re
import shutil
import signal
import stat
import subprocess
import textwrap
import time
from pathlib import Path

import pytest

TRIAGE_DIR = Path(__file__).resolve().parents[2] / "tools" / "triage-eval"

STUBS = {
    "aws": """\
        #!/usr/bin/env bash
        echo "aws $*" >> "$STUB_LOG"
        case "$*" in
          *"sts get-caller-identity"*) echo 123456789012 ;;
          *"eks list-clusters"*) echo "${STUB_CLUSTERS:-}" ;;
          *"eks describe-cluster-versions"*"STANDARD_SUPPORT\\`]"*) echo "${STUB_STANDARD:-1.33	1.34	1.32}" ;;
          *"eks describe-cluster-versions"*) echo "${STUB_SUPPORTED-1.33	1.34	1.32	1.31}" ;;
          *"eks describe-cluster"*"cluster.status"*) [[ "${STUB_NO_CLUSTER:-0}" == "1" ]] && exit 254; echo ACTIVE ;;
          *"eks describe-cluster"*) echo "${STUB_TAG:-None}" ;;
          *"cloudformation list-stacks"*) echo "${STUB_STACKS:-}" ;;
          *"cloudformation describe-stacks"*) echo "${STUB_STACK_STATUS:-ROLLBACK_COMPLETE}" ;;
          *"cloudformation delete-stack"*) exit "${STUB_CFN_RC:-0}" ;;
        esac
        """,
    "eksctl": """\
        #!/usr/bin/env bash
        echo "eksctl $*" >> "$STUB_LOG"
        case "$1" in
          create) exit "${STUB_CREATE_RC:-0}" ;;
          delete) exit "${STUB_DELETE_RC:-0}" ;;
        esac
        """,
    "kubectl": """\
        #!/usr/bin/env bash
        echo "kubectl $*" >> "$STUB_LOG"
        case "$*" in
          *port-forward*) echo $$ >> "$STUB_PF_PIDS"; exec sleep 300 ;;
          *"get --raw"*) exit "${STUB_PROBE_RC:-0}" ;;
          *"jsonpath={.status.readyReplicas}"*) echo "${STUB_READY-1}" ;;
          *"--dry-run=client"*) echo "kind: Namespace" ;;
          *"-f -"*) cat > /dev/null ;;
        esac
        exit 0
        """,
    "helm": """\
        #!/usr/bin/env bash
        echo "helm $*" >> "$STUB_LOG"
        """,
    "curl": """\
        #!/usr/bin/env bash
        exit 0
        """,
}

RUNNER_STUB = """\
    import os, sys, time
    out = sys.argv[sys.argv.index("--out") + 1]
    with open(os.environ["STUB_LOG"], "a") as f:
        f.write("runner " + " ".join(sys.argv[1:]) + "\\n")
    time.sleep(float(os.environ.get("STUB_RUN_SLEEP", "0")))
    open(out, "w").write("{}")
    sys.exit(int(os.environ.get("STUB_RUN_RC", "0")))
    """


@pytest.fixture
def sandbox(tmp_path):
    dest = tmp_path / "triage-eval"
    shutil.copytree(TRIAGE_DIR, dest, ignore=shutil.ignore_patterns("results", "__pycache__"))
    (dest / "scenarios" / "run_portability.py").write_text(textwrap.dedent(RUNNER_STUB))

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in STUBS.items():
        stub = bin_dir / name
        stub.write_text(textwrap.dedent(body))
        stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    return dest, bin_dir, tmp_path


def _run(sandbox, **extra_env):
    dest, bin_dir, tmp_path = sandbox
    out_dir = tmp_path / "out"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "AWS_PROFILE": "test",
        "OUT_DIR": str(out_dir),
        "STUB_LOG": str(tmp_path / "calls.log"),
        "STUB_PF_PIDS": str(tmp_path / "pf.pids"),
    }
    env.update(extra_env)
    result = subprocess.run(
        ["bash", str(dest / "portability" / "eks_run.sh")],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    log_file = tmp_path / "calls.log"
    calls = log_file.read_text().splitlines() if log_file.exists() else []
    return result, calls, out_dir


def _deletes(calls):
    return [c for c in calls if c.startswith("eksctl delete cluster")]


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_full_run_deletes_cluster_and_writes_evidence(sandbox):
    result, calls, out_dir = _run(sandbox)

    assert result.returncode == 0, result.stderr
    assert any(c.startswith("eksctl create cluster -f") for c in calls)
    assert len(_deletes(calls)) == 1
    runner = [c for c in calls if c.startswith("runner ")]
    assert runner and "--namespace boutique --deployment productcatalogservice" in runner[0]
    assert (out_dir / "portability.json").exists()
    steps = [json.loads(line)["step"] for line in (out_dir / "install.jsonl").read_text().splitlines()]
    assert steps[0] == "preflight" and steps[-1] == "delete_cluster"
    summary = json.loads((out_dir / "summary.json").read_text())
    assert "estimated_cost_usd" in summary
    config = (out_dir / "eksctl-cluster.yaml").read_text()
    assert "purpose: sre-triage-eval-portability" in config
    assert "instanceType: m6i.large" in config


def test_port_forwards_are_stopped(sandbox):
    _, _, tmp_path = sandbox
    result, _, _ = _run(sandbox)

    assert result.returncode == 0, result.stderr
    pids = [int(p) for p in (tmp_path / "pf.pids").read_text().split()]
    assert len(pids) == 2
    time.sleep(0.2)
    assert not any(_alive(p) for p in pids)


def test_failed_run_still_deletes_cluster(sandbox):
    result, calls, _ = _run(sandbox, STUB_RUN_RC="3")

    assert result.returncode == 3
    assert len(_deletes(calls)) == 1


def test_failed_create_still_deletes_partial_cluster(sandbox):
    result, calls, _ = _run(sandbox, STUB_CREATE_RC="1")

    assert result.returncode == 1
    assert len(_deletes(calls)) == 1
    assert not any(c.startswith("helm upgrade") for c in calls)


def test_watchdog_stops_run_and_deletes_cluster(sandbox):
    started = time.time()
    result, calls, _ = _run(sandbox, STUB_RUN_SLEEP="30", WATCHDOG_SECONDS="2")

    assert time.time() - started < 20
    assert result.returncode == 128 + signal.SIGTERM
    assert "time limit" in result.stderr
    assert len(_deletes(calls)) == 1


def test_keep_cluster_skips_delete(sandbox):
    result, calls, _ = _run(sandbox, KEEP_CLUSTER="1")

    assert result.returncode == 0
    assert _deletes(calls) == []
    assert "still up and billing" in result.stderr


def test_failed_delete_is_loud_and_nonzero(sandbox):
    result, _, _ = _run(sandbox, STUB_DELETE_RC="1")

    assert result.returncode == 1
    assert "may still be billing" in result.stderr


def test_refuses_when_a_previous_cluster_exists(sandbox):
    result, calls, _ = _run(sandbox, STUB_CLUSTERS="old-run", STUB_TAG="sre-triage-eval-portability")

    assert result.returncode == 1
    assert "already exists" in result.stderr
    assert not any(c.startswith("eksctl create") for c in calls)
    assert _deletes(calls) == []


def test_unrelated_cluster_does_not_block(sandbox):
    result, calls, _ = _run(sandbox, STUB_CLUSTERS="prod-cluster", STUB_TAG="None")

    assert result.returncode == 0, result.stderr
    assert any(c.startswith("eksctl create") for c in calls)


def test_requires_aws_profile(sandbox):
    result, calls, _ = _run(sandbox, AWS_PROFILE="")

    assert result.returncode != 0
    assert "AWS_PROFILE" in result.stderr
    assert calls == []


def test_chart_version_matches_kind_setup():
    eks = (TRIAGE_DIR / "portability" / "eks_run.sh").read_text()
    kind = (TRIAGE_DIR / "setup_cluster.sh").read_text()
    eks_version = re.search(r'^KPS_CHART_VERSION="([^"]+)"', eks, re.M).group(1)
    kind_version = re.search(r'KPS_CHART_VERSION="\$\{KPS_CHART_VERSION:-([^}]+)\}"', kind).group(1)
    assert eks_version == kind_version


def test_version_defaults_to_newest_standard_support(sandbox):
    result, _, out_dir = _run(sandbox)

    assert result.returncode == 0, result.stderr
    assert 'version: "1.34"' in (out_dir / "eksctl-cluster.yaml").read_text()


def test_unsupported_version_is_refused_before_create(sandbox):
    result, calls, _ = _run(sandbox, K8S_VERSION="1.30")

    assert result.returncode != 0
    assert "not a version EKS creates now" in result.stderr
    assert not any(c.startswith("eksctl create") for c in calls)
    assert _deletes(calls) == []


def test_explicit_supported_version_is_kept(sandbox):
    result, _, out_dir = _run(sandbox, K8S_VERSION="1.31")

    assert result.returncode == 0, result.stderr
    assert 'version: "1.31"' in (out_dir / "eksctl-cluster.yaml").read_text()


def test_unreadable_versions_without_explicit_version_refuses(sandbox):
    result, calls, _ = _run(sandbox, STUB_SUPPORTED="")

    assert result.returncode != 0
    assert "set K8S_VERSION" in result.stderr
    assert not any(c.startswith("eksctl create") for c in calls)


def test_create_without_control_plane_removes_leftover_stacks(sandbox):
    result, calls, _ = _run(
        sandbox,
        STUB_CREATE_RC="1",
        STUB_NO_CLUSTER="1",
        STUB_STACKS="eksctl-sre-eval-portability-cluster",
    )

    assert result.returncode == 1
    assert _deletes(calls) == []
    assert any("cloudformation delete-stack" in c and "eksctl-sre-eval-portability-cluster" in c for c in calls)
    assert any("stack-delete-complete" in c for c in calls)
    assert "may still be billing" not in result.stderr


def test_failed_stack_cleanup_is_loud(sandbox):
    result, _, _ = _run(
        sandbox,
        STUB_CREATE_RC="1",
        STUB_NO_CLUSTER="1",
        STUB_STACKS="eksctl-sre-eval-portability-cluster",
        STUB_CFN_RC="1",
    )

    assert result.returncode == 1
    assert "may still be billing" in result.stderr
    assert "eksctl-sre-eval-portability-*" in result.stderr


def _probe_lines(out_dir):
    log = out_dir / "service-probe.log"
    return log.read_text().splitlines() if log.exists() else []


def test_no_probe_by_default(sandbox):
    result, calls, out_dir = _run(sandbox)

    assert result.returncode == 0, result.stderr
    assert not (out_dir / "service-probe.log").exists()
    assert not any("get --raw" in c for c in calls)


def test_probe_reads_the_service_during_the_run_and_stops_with_it(sandbox):
    result, calls, out_dir = _run(sandbox, PROBE_SERVICE="frontend:80", PROBE_SECONDS="0.2", STUB_RUN_SLEEP="1")

    assert result.returncode == 0, result.stderr
    raw = [c for c in calls if "get --raw" in c]
    assert raw and "/api/v1/namespaces/boutique/services/frontend:80/proxy/" in raw[0]
    lines = _probe_lines(out_dir)
    assert len(lines) >= 2
    assert all(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ answer=ok ready=1", line) for line in lines)
    time.sleep(0.8)
    assert _probe_lines(out_dir) == lines, "the probe outlived the run"
    assert len(_deletes(calls)) == 1


def test_probe_records_a_failing_service_with_ready_pods(sandbox):
    result, _, out_dir = _run(
        sandbox, PROBE_SERVICE="frontend:80", PROBE_SECONDS="0.2", STUB_RUN_SLEEP="0.6", STUB_PROBE_RC="1"
    )

    assert result.returncode == 0, result.stderr
    lines = _probe_lines(out_dir)
    assert lines and all(line.endswith("answer=fail ready=1") for line in lines)


def test_probe_counts_no_ready_replica_as_zero(sandbox):
    _, _, out_dir = _run(sandbox, PROBE_SERVICE="frontend:80", PROBE_SECONDS="0.2", STUB_RUN_SLEEP="0.6", STUB_READY="")

    lines = _probe_lines(out_dir)
    assert lines and all(line.endswith("ready=0") for line in lines)


def test_probe_is_stopped_when_the_run_fails(sandbox):
    result, calls, out_dir = _run(
        sandbox, PROBE_SERVICE="frontend:80", PROBE_SECONDS="0.2", STUB_RUN_SLEEP="0.6", STUB_RUN_RC="3"
    )

    assert result.returncode != 0
    lines = _probe_lines(out_dir)
    time.sleep(0.8)
    assert _probe_lines(out_dir) == lines
    assert len(_deletes(calls)) == 1
