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
"""

from __future__ import annotations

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


GENERIC_FAMILIES: dict[str, Callable[[ExecKube, str, str], RevisionFault]] = {
    "unschedulable_pod": assign_fault,
    "bad_command": bad_command_fault,
    "bad_image": bad_image_fault,
}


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
        for family, predicate in (("bad_command", bad_command_set), ("bad_image", bad_image_set)):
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

    def recover(self) -> dict:
        if self._active is None:
            return {"recovered": False, "reason": "no active fault"}
        fault, family = self._active, self._active_family
        detail = fault.recover()
        self._active = self._active_family = None
        status = self._rollout_status()
        if "successfully rolled out" not in status:
            raise RevisionFaultError(f"{self.deployment!r} did not become ready after recovery: {status[-200:]!r}")
        return {"family": family, "revision_recovery": detail, "rollout": "ready"}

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
