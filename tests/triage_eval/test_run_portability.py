"""Portability run: two controls that must stay quiet, then one injection per generic family."""

from __future__ import annotations

import json

from scenarios.run_portability import MetaAlertFilter, run_control, run_portability, summarize


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeAlerts:
    def __init__(self):
        self.firing: dict[str, dict] = {}
        self.namespace = None
        self.always_unsettled: list[str] = []

    def firing_alerts(self):
        return dict(self.firing)

    def firing_fingerprints(self):
        return set(self.firing)

    def unsettled_signals(self):
        return list(self.always_unsettled)


class FakeInjector:
    def __init__(self, alerts, *, silent=(), restart_alerts=False, restart_fails=False):
        self.alerts = alerts
        self.silent = set(silent)
        self.restart_alerts = restart_alerts
        self.restart_fails = restart_fails
        self.calls: list[str] = []

    def prepare(self):
        self.calls.append("prepare")
        return {"app_namespace": "boutique", "deployment": "productcatalogservice"}

    def benign_restart(self):
        self.calls.append("benign_restart")
        if self.restart_fails:
            raise RuntimeError("rollout never completed")
        if self.restart_alerts:
            self.alerts.firing = {"fp-restart": {"alertname": "KubePodNotReady", "labels": {"namespace": "boutique"}}}
        return {"restarted": True}

    def inject(self, family):
        self.calls.append(f"inject:{family}")
        if family not in self.silent:
            self.alerts.firing = {f"fp-{family}": {"alertname": "KubePodNotReady", "labels": {"namespace": "boutique"}}}

    def recover(self):
        self.calls.append("recover")
        self.alerts.firing = {}
        return {"rollout": "ready"}

    def cleanup(self):
        self.calls.append("cleanup")
        return {}


def _run(alerts, injector, tmp_path, families=("bad_command", "bad_image")):
    return run_portability(
        families,
        injector=injector,
        alerts=alerts,
        clock=FakeClock(),
        quiet_seconds=60,
        benign_watch_seconds=60,
        alert_timeout_seconds=30,
        poll_seconds=5,
        out_path=tmp_path / "portability.json",
    )


def test_quiet_controls_and_detected_faults_make_the_run_portable(tmp_path):
    alerts = FakeAlerts()
    injector = FakeInjector(alerts)

    payload = _run(alerts, injector, tmp_path)

    assert alerts.namespace == "boutique"
    assert [c["verdict"] for c in payload["controls"]] == ["quiet", "quiet"]
    assert payload["summary"] == {
        "controls_quiet": True,
        "faults_measured": True,
        "portable": True,
        "detected": ["bad_command", "bad_image"],
        "not_detected": [],
        "not_measured": [],
    }
    # Controls run before any injection, the restart exactly once.
    assert injector.calls.index("benign_restart") < injector.calls.index("inject:bad_command")
    assert injector.calls.count("benign_restart") == 1
    written = json.loads((tmp_path / "portability.json").read_text())
    assert written["complete"] is True and written["summary"]["portable"] is True


def test_a_fault_nobody_alerted_on_is_a_finding_not_a_portability_failure(tmp_path):
    alerts = FakeAlerts()

    payload = _run(alerts, FakeInjector(alerts, silent={"bad_image"}), tmp_path)

    assert payload["summary"]["portable"] is True
    assert payload["summary"]["not_detected"] == ["bad_image"]
    assert payload["summary"]["detected"] == ["bad_command"]


def test_an_alert_during_the_benign_restart_fails_the_control(tmp_path):
    alerts = FakeAlerts()

    payload = _run(alerts, FakeInjector(alerts, restart_alerts=True), tmp_path)

    restart = payload["controls"][1]
    assert restart["verdict"] == "alerted"
    assert restart["unexpected_alerts"][0]["alertname"] == "KubePodNotReady"
    assert payload["summary"]["controls_quiet"] is False
    assert payload["summary"]["portable"] is False


def test_a_control_whose_stimulus_failed_is_not_measured_never_quiet(tmp_path):
    alerts = FakeAlerts()

    payload = _run(alerts, FakeInjector(alerts, restart_fails=True), tmp_path)

    restart = payload["controls"][1]
    assert restart["verdict"] == "not_measured"
    assert "rollout never completed" in restart["error"]
    assert payload["summary"]["portable"] is False


def test_a_control_on_an_app_that_never_settles_is_not_measured():
    alerts = FakeAlerts()
    alerts.always_unsettled = ["pod_not_ready cartservice-1"]

    control = run_control("quiet", alerts=alerts, clock=FakeClock(), watch_seconds=60, poll_seconds=5)

    assert control.verdict == "not_measured"
    assert "never settled" in control.error


def test_an_alert_already_firing_at_the_baseline_is_not_counted_against_the_control():
    alerts = FakeAlerts()
    alerts.firing = {"fp-old": {"alertname": "KubeJobFailed", "labels": {}}}

    control = run_control("quiet", alerts=alerts, clock=FakeClock(), watch_seconds=60, poll_seconds=5)

    assert control.verdict == "quiet"
    assert control.watched_seconds >= 60


def test_summarize_with_no_evidence_is_not_portable():
    assert summarize([], [])["portable"] is False


INFO_INHIBITOR = {"alertname": "InfoInhibitor", "labels": {"namespace": "boutique", "severity": "none"}}


def test_a_meta_alert_alone_does_not_fail_a_control_or_count_as_a_detection(tmp_path):
    alerts = FakeAlerts()

    class ThrottledRestart(FakeInjector):
        def benign_restart(self):
            self.alerts.firing = {"fp-meta": INFO_INHIBITOR}
            return {"restarted": True}

        def inject(self, family):
            self.calls.append(f"inject:{family}")  # the fault raises no alert of its own

        def recover(self):
            self.calls.append("recover")
            return {"rollout": "ready"}

    payload = _run(alerts, ThrottledRestart(alerts), tmp_path, families=("bad_image",))

    assert payload["controls"][1]["verdict"] == "quiet"
    assert payload["summary"]["not_detected"] == ["bad_image"]
    # Dropped, and said so in the output.
    assert payload["ignored_alertnames"] == ["InfoInhibitor"]
    written = json.loads((tmp_path / "portability.json").read_text())
    assert [a["alertname"] for a in written["ignored_alerts"]] == ["InfoInhibitor"]


def test_the_filter_keeps_real_alerts_and_scopes_the_inner_gateway():
    alerts = FakeAlerts()
    alerts.firing = {"fp-meta": INFO_INHIBITOR, "fp-real": {"alertname": "KubePodNotReady", "labels": {}}}
    filtered = MetaAlertFilter(alerts)

    filtered.namespace = "boutique"

    assert alerts.namespace == "boutique"
    assert filtered.firing_fingerprints() == {"fp-real"}
    assert set(filtered.dropped) == {"fp-meta"}
