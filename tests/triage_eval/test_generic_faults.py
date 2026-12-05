"""Generic injector: an app that is already running, one named deployment, nothing deleted."""

from __future__ import annotations

import pytest

from adapters.generic_faults import (
    BAD_BINARY,
    BAD_HOST,
    BAD_IMAGE,
    DEFAULT_FAMILIES,
    GENERIC_FAMILIES,
    GenericFaultInjector,
    bad_command_set,
    bad_dependency_address_set,
    bad_image_set,
)
from adapters.revision_faults import RevisionFaultError, assign_pinned
from fake_deployment_kube import FakeDeploymentKube

NAMESPACE = "boutique"
SERVICE = "productcatalogservice"


class FakeAppKube(FakeDeploymentKube):
    """Adds the two rollout verbs the generic injector runs on top of the revision fake."""

    def __init__(self, *args, rollout_ready=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.rollout_ready = rollout_ready
        self.restarts = 0

    def exec_command(self, command, input_data=None):
        if command.startswith("kubectl rollout status"):
            self.commands.append(command)
            if self.rollout_ready:
                return f'deployment "{self.name}" successfully rolled out\n'
            return "error: timed out waiting for the condition\n"
        if command.startswith("kubectl rollout restart"):
            self.commands.append(command)
            self.restarts += 1
            return f"deployment.apps/{self.name} restarted\n"
        return super().exec_command(command, input_data)


def _kube(**kwargs):
    # No `command`: the container runs the image's entrypoint, the common case outside AIOpsLab.
    container = {
        "name": "server",
        "image": "example/catalog:v1",
        "env": [
            {"name": "PORT", "value": "3550"},
            {"name": "LISTEN_ADDR", "value": "0.0.0.0:3550"},
            {"name": "STORE_ADDR", "value": "store:6379"},
            {"name": "POD_IP", "valueFrom": {"fieldRef": {"fieldPath": "status.podIP"}}},
        ],
    }
    kube = FakeAppKube(SERVICE, NAMESPACE, [container], **kwargs)
    kube.deployment["status"] = {"readyReplicas": 1}
    return kube


def _injector(kube):
    return GenericFaultInjector(NAMESPACE, SERVICE, kubectl=kube)


PREDICATE = {
    "unschedulable_pod": assign_pinned,
    "bad_command": bad_command_set,
    "bad_image": bad_image_set,
    "bad_dependency_address": bad_dependency_address_set,
}


def test_every_family_is_covered_and_the_silent_one_only_runs_when_asked_for():
    assert set(GENERIC_FAMILIES) == set(PREDICATE)
    assert set(DEFAULT_FAMILIES) == set(PREDICATE) - {"bad_dependency_address"}


def test_prepare_only_reads_and_reports_the_namespace_it_was_given():
    kube = _kube()
    detail = _injector(kube).prepare()

    assert detail["app_namespace"] == NAMESPACE
    assert detail["app_deployed_by_injector"] is False
    assert all(c.startswith("kubectl get deployment") for c in kube.commands)


@pytest.mark.parametrize("family", sorted(GENERIC_FAMILIES))
def test_inject_lands_as_a_new_revision_and_recover_undoes_to_the_good_one(family):
    kube = _kube()
    injector = _injector(kube)
    good = kube.revision

    injector.inject(family)
    assert PREDICATE[family](kube.deployment)
    assert kube.revision == good + 1
    assert kube.deployment["spec"]["strategy"]["type"] == "Recreate"

    detail = injector.recover()
    assert not PREDICATE[family](kube.deployment)
    assert detail["revision_recovery"] == {"undo_ran": True, "to_revision": str(good), "strategy_restored": "RollingUpdate"}
    assert detail["rollout"] == "ready"
    assert kube.deployment["spec"]["template"] == kube.history[good]
    assert detail.get("ready_before_recovery") == (True if family == "bad_dependency_address" else None)


def test_bad_command_and_bad_image_write_the_expected_values():
    kube = _kube()
    injector = _injector(kube)

    injector.inject("bad_command")
    assert kube.deployment["spec"]["template"]["spec"]["containers"][0]["command"] == [BAD_BINARY]
    injector.recover()
    assert "command" not in kube.deployment["spec"]["template"]["spec"]["containers"][0]

    injector.inject("bad_image")
    assert kube.deployment["spec"]["template"]["spec"]["containers"][0]["image"] == BAD_IMAGE
    injector.recover()
    assert kube.deployment["spec"]["template"]["spec"]["containers"][0]["image"] == "example/catalog:v1"


def test_an_inject_that_did_not_land_raises_and_is_never_a_verdict():
    injector = _injector(_kube(inert=True))

    with pytest.raises(RevisionFaultError, match="did not land"):
        injector.inject("bad_command")


def test_second_inject_without_recover_is_refused():
    injector = _injector(_kube())
    injector.inject("bad_image")

    with pytest.raises(RevisionFaultError, match="still active"):
        injector.inject("bad_command")


def test_recover_that_never_becomes_ready_raises():
    kube = _kube(rollout_ready=False)
    injector = _injector(kube)
    injector.inject("unschedulable_pod")

    with pytest.raises(RevisionFaultError, match="did not become ready"):
        injector.recover()


def test_cleanup_undoes_an_active_fault_and_never_deletes_anything():
    kube = _kube()
    injector = _injector(kube)
    injector.inject("bad_image")

    detail = injector.cleanup()

    assert detail["namespace_deleted"] is False
    assert not bad_image_set(kube.deployment)
    assert not any("delete" in c for c in kube.commands)
    assert injector.cleanup() == {"cleanup": "nothing to undo", "namespace_deleted": False}


def test_prepare_refuses_a_deployment_left_faulty_by_a_previous_run():
    kube = _kube()
    _injector(kube).inject("bad_image")

    with pytest.raises(RevisionFaultError, match="previous run did not recover"):
        _injector(kube).prepare()


def test_benign_restart_restarts_once_and_is_refused_while_a_fault_is_active():
    kube = _kube()
    injector = _injector(kube)

    assert injector.benign_restart() == {"restarted": True, "rollout": "ready"}
    assert kube.restarts == 1

    injector.inject("bad_command")
    with pytest.raises(RevisionFaultError, match="while a fault is active"):
        injector.benign_restart()


def test_bad_dependency_address_breaks_only_the_dependency_and_keeps_the_port():
    kube = _kube()
    _injector(kube).inject("bad_dependency_address")

    env = {e["name"]: e.get("value") for e in kube.deployment["spec"]["template"]["spec"]["containers"][0]["env"]}
    assert env == {"PORT": "3550", "LISTEN_ADDR": "0.0.0.0:3550", "STORE_ADDR": f"{BAD_HOST}:6379", "POD_IP": None}


def test_bad_dependency_address_needs_a_dependency_to_break():
    kube = FakeAppKube(SERVICE, NAMESPACE, [{"name": "server", "image": "example/catalog:v1"}])
    injector = _injector(kube)

    with pytest.raises(RevisionFaultError, match="nothing to break"):
        injector.inject("bad_dependency_address")


def test_a_silent_fault_that_takes_the_pod_down_raises_and_can_still_be_recovered():
    kube = _kube(rollout_ready=False)
    injector = _injector(kube)

    with pytest.raises(RevisionFaultError, match="not ready"):
        injector.inject("bad_dependency_address")

    kube.rollout_ready = True
    injector.recover()
    assert not bad_dependency_address_set(kube.deployment)


def test_prepare_refuses_a_leftover_bad_dependency_address():
    kube = _kube()
    _injector(kube).inject("bad_dependency_address")

    with pytest.raises(RevisionFaultError, match="previous run did not recover"):
        _injector(kube).prepare()
