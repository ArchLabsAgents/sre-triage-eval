"""Fault injection on an application this repo did not deploy.

Why: AIOpsLabFaultInjector (scenarios/run_continuous_admission.py) deploys the app itself, reads
its namespace from AIOpsLab metadata and deletes that namespace on cleanup. None of that holds in
someone else's staging cluster: the app is already there, it belongs to its owner, and the only
thing the run may touch is one named deployment. This injector takes a namespace and a deployment
by name, talks to the cluster through plain kubectl, and never creates or deletes anything.

Every family here is revision-preserving (adapters/revision_faults.py): the bad spec lands as a
new revision of the same deployment and recovery is `rollout undo` to the revision recorded
before the patch. That keeps the recovery independent of what the fault was, and leaves the
deployment's own history as the audit trail of what the run did.

Families (each names the mechanism, none is specific to an app):
- unschedulable_pod: nodeSelector pins a node that does not exist; the pod stays Pending.
- bad_command: the first container's command is a binary that is not in the image; the container
  never starts.
- bad_image: the first container's image points at a registry that cannot resolve (RFC 2606
  `.invalid`); the pull never succeeds.

Silent family (SILENT_FAMILIES): the pods stay ready and the app is degraded anyway.
- bad_dependency_address: the first env var holding a `host:port` points at a host that cannot
  resolve, same port. The process starts and passes its own probes; calls to that dependency fail.
  It needs a deployment that has such a variable, so it only runs when asked for.
"""

from __future__ import annotations

import re
import subprocess
from typing import Any, Callable

from adapters.revision_faults import (
    ExecKube,
    RevisionFault,
    RevisionFaultError,
    _pod_spec,
    assign_fault,
    read_deployment,
)

BAD_BINARY = "/sslm-fault/no-such-binary"
BAD_IMAGE = "registry.invalid/sslm-fault/missing:0"
BAD_HOST = "sslm-fault.invalid"
# A literal env value naming another process: optional scheme-less hostname plus port.
HOST_PORT = re.compile(r"^(?P<host>[A-Za-z0-9][A-Za-z0-9.-]*):(?P<port>\d{1,5})$")
# Values that name the pod itself are listen addresses, not dependencies.
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "0.0.0.0"})
DEFAULT_ROLLOUT_TIMEOUT_SECONDS = 300
KUBECTL_TIMEOUT_SECONDS = 120


class SubprocessKube:
    """kubectl through the local kubeconfig, with the same contract as AIOpsLab's
    KubeCtl.exec_command: stderr is returned, never raised. Callers read the state back instead
    of trusting the return value (revision_faults.py does, for every step)."""

    def exec_command(self, command: str, input_data: Any = None) -> str:
        try:
            completed = subprocess.run(  # noqa: S602 - commands are built here, never from input
                command,
                shell=True,
                capture_output=True,
                text=True,
                input=input_data,
                timeout=KUBECTL_TIMEOUT_SECONDS + DEFAULT_ROLLOUT_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            return f"timeout: {exc}"
        return completed.stdout if completed.returncode == 0 else (completed.stdout + completed.stderr)


def _first_container(deployment: dict) -> dict:
    containers = _pod_spec(deployment).get("containers") or []
    if not containers:
        raise RevisionFaultError("deployment has no containers")
    return containers[0]


def bad_command_set(deployment: dict) -> bool:
    return any((c.get("command") or []) == [BAD_BINARY] for c in _pod_spec(deployment).get("containers") or [])


def bad_command_patch(deployment: dict) -> tuple[str, Any]:
    # "add" replaces an existing member and creates a missing one (RFC 6902), so this works on a
    # container that sets `command` and on one that runs the image's entrypoint.
    _first_container(deployment)
    return "json", [{"op": "add", "path": "/spec/template/spec/containers/0/command", "value": [BAD_BINARY]}]


def bad_image_set(deployment: dict) -> bool:
    return any(c.get("image") == BAD_IMAGE for c in _pod_spec(deployment).get("containers") or [])


def bad_image_patch(deployment: dict) -> tuple[str, Any]:
    _first_container(deployment)
    return "json", [{"op": "add", "path": "/spec/template/spec/containers/0/image", "value": BAD_IMAGE}]


def bad_command_fault(kubectl: ExecKube, namespace: str, service: str) -> RevisionFault:
    return RevisionFault(kubectl, namespace, service, bad_command_set, bad_command_patch)


def bad_image_fault(kubectl: ExecKube, namespace: str, service: str) -> RevisionFault:
    return RevisionFault(kubectl, namespace, service, bad_image_set, bad_image_patch)


def _env_addresses(deployment: dict):
    """(container index, env index, name, host, port) of every literal host:port env value."""
    for i, container in enumerate(_pod_spec(deployment).get("containers") or []):
        for j, env in enumerate(container.get("env") or []):
            match = HOST_PORT.match(str(env.get("value") or ""))
            if match:
                yield i, j, env.get("name"), match["host"], match["port"]


def bad_dependency_address_set(deployment: dict) -> bool:
    return any(host == BAD_HOST for *_, host, _port in _env_addresses(deployment))


def bad_dependency_address_patch(deployment: dict) -> tuple[str, Any]:
    for i, j, _name, host, port in _env_addresses(deployment):
        if host not in LOCAL_HOSTS:
            path = f"/spec/template/spec/containers/{i}/env/{j}/value"
            return "json", [{"op": "replace", "path": path, "value": f"{BAD_HOST}:{port}"}]
    raise RevisionFaultError("no env var holds the host:port of a dependency; nothing to break")


def bad_dependency_address_fault(kubectl: ExecKube, namespace: str, service: str) -> RevisionFault:
    return RevisionFault(kubectl, namespace, service, bad_dependency_address_set, bad_dependency_address_patch)


GENERIC_FAMILIES: dict[str, Callable[[ExecKube, str, str], RevisionFault]] = {
    "unschedulable_pod": assign_fault,
    "bad_command": bad_command_fault,
    "bad_image": bad_image_fault,
    "bad_dependency_address": bad_dependency_address_fault,
}
SILENT_FAMILIES = frozenset({"bad_dependency_address"})
# What a run injects when not told otherwise: these apply to any deployment.
DEFAULT_FAMILIES = tuple(sorted(set(GENERIC_FAMILIES) - SILENT_FAMILIES))


class GenericFaultInjector:
    """FaultInjector (scenarios/run_continuous_admission.py) for an app that is already running.

    prepare() only reads; cleanup() only undoes a fault this injector left active. The namespace
    and everything else in it are never created, restarted or deleted here.
    """

    def __init__(
        self,
        namespace: str,
        deployment: str,
        *,
        kubectl: ExecKube | None = None,
        rollout_timeout_seconds: int = DEFAULT_ROLLOUT_TIMEOUT_SECONDS,
    ) -> None:
        self.namespace = namespace
        self.deployment = deployment
        self.kubectl: ExecKube = kubectl or SubprocessKube()
        self.rollout_timeout_seconds = rollout_timeout_seconds
        self._active: RevisionFault | None = None
        self._active_family: str | None = None

    def _rollout_status(self) -> str:
        return (
            self.kubectl.exec_command(
                f"kubectl rollout status deployment/{self.deployment} -n {self.namespace} "
                f"--timeout={self.rollout_timeout_seconds}s"
            )
            or ""
        ).strip()

    def prepare(self) -> dict:
        deployment = read_deployment(self.kubectl, self.namespace, self.deployment)
        for family, predicate in (
            ("bad_command", bad_command_set),
            ("bad_image", bad_image_set),
            ("bad_dependency_address", bad_dependency_address_set),
        ):
            if predicate(deployment):
                raise RevisionFaultError(
                    f"{self.deployment!r} already carries {family} before the run: a previous run did not recover"
                )
        spec = deployment.get("spec") or {}
        return {
            "app_namespace": self.namespace,
            "deployment": self.deployment,
            "replicas": spec.get("replicas"),
            "strategy": (spec.get("strategy") or {}).get("type"),
            "app_deployed_by_injector": False,
        }

    def inject(self, family: str) -> None:
        if self._active is not None:
            raise RevisionFaultError(f"{self._active_family!r} is still active, recover() first")
        if family not in GENERIC_FAMILIES:
            raise RevisionFaultError(f"unknown family {family!r}, known: {sorted(GENERIC_FAMILIES)}")
        fault = GENERIC_FAMILIES[family](self.kubectl, self.namespace, self.deployment)
        # Recorded before inject(): a half-landed inject still needs recover() to put it back.
        self._active, self._active_family = fault, family
        fault.inject()
        if family in SILENT_FAMILIES:
            # A silent fault that takes the pod down is a different fault: never give it a verdict.
            status = self._rollout_status()
            if "successfully rolled out" not in status:
                raise RevisionFaultError(f"{family!r} left {self.deployment!r} not ready: {status[-200:]!r}")

    def recover(self) -> dict:
        if self._active is None:
            return {"recovered": False, "reason": "no active fault"}
        fault, family = self._active, self._active_family
        # Read before the undo: did the pods stay ready for as long as the fault was watched?
        silent = {"ready_before_recovery": self._ready_now()} if family in SILENT_FAMILIES else {}
        detail = fault.recover()
        self._active = self._active_family = None
        status = self._rollout_status()
        if "successfully rolled out" not in status:
            raise RevisionFaultError(f"{self.deployment!r} did not become ready after recovery: {status[-200:]!r}")
        return {"family": family, "revision_recovery": detail, "rollout": "ready", **silent}

    def _ready_now(self) -> bool | None:
        try:
            deployment = read_deployment(self.kubectl, self.namespace, self.deployment)
        except RevisionFaultError:
            return None
        wanted = (deployment.get("spec") or {}).get("replicas", 1)
        return ((deployment.get("status") or {}).get("readyReplicas") or 0) >= wanted

    def cleanup(self) -> dict:
        if self._active is None:
            return {"cleanup": "nothing to undo", "namespace_deleted": False}
        return {"cleanup": self.recover(), "namespace_deleted": False}

    def probe(self) -> dict:
        if self._active is None:
            return {"root_cause_fixed": None, "reason": "no active fault"}
        try:
            deployment = read_deployment(self.kubectl, self.namespace, self.deployment)
            return {"root_cause_fixed": not self._active._faulty(deployment)}
        except RevisionFaultError as exc:
            return {"root_cause_fixed": None, "reason": str(exc)}

    def benign_restart(self) -> dict:
        """A change that is not a fault: restart the deployment and wait for it to be ready. The
        negative control with a stimulus: a symptom rule must stay quiet through it."""
        if self._active is not None:
            raise RevisionFaultError("benign restart while a fault is active would measure the fault")
        self.kubectl.exec_command(f"kubectl rollout restart deployment/{self.deployment} -n {self.namespace}")
        status = self._rollout_status()
        if "successfully rolled out" not in status:
            raise RevisionFaultError(f"benign restart of {self.deployment!r} did not complete: {status[-200:]!r}")
        return {"restarted": True, "rollout": "ready"}
