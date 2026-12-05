import json

import pytest

from scenarios.run_continuous_admission import R1Error
from scenarios.run_rule_comparison import RuleSelector, resolve_rules, run_rule_comparison

CURRENT = {"name": "Down", "labels": {"variant": "current"}, "query": "a", "duration": 120, "health": "ok"}
CANDIDATE = {"name": "Down", "labels": {"variant": "candidate"}, "query": "b", "duration": 60, "health": "ok"}
SELECTORS = {role: RuleSelector.parse(f'Down{{variant="{role}"}}') for role in ("current", "candidate")}


class Clock:
    now = 0.0

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(seconds, 0.001)


class World:
    """Injector and alert gateway in one: `delays[family][role]` is when that rule fires."""

    def __init__(self, clock, delays=None, noisy_on_restart=(), broken_recover=False):
        self.clock, self.delays = clock, delays or {}
        self.noisy_on_restart, self.broken_recover = noisy_on_restart, broken_recover
        self.active = None
        self.noise_until = -1.0
        self.injected = []

    def prepare(self):
        return {"app_namespace": "shop"}

    def inject(self, family):
        self.active = (family, self.clock.time())
        self.injected.append(family)

    def recover(self):
        if self.broken_recover:
            raise RuntimeError("undo failed")
        self.active = None
        return {}

    def cleanup(self):
        return {}

    def benign_restart(self):
        self.noise_until = self.clock.time() + 30
        return {}

    def unsettled_signals(self):
        return []

    def firing_alerts(self):
        roles = []
        if self.clock.time() <= self.noise_until:
            roles += list(self.noisy_on_restart)
        if self.active:
            family, since = self.active
            roles += [r for r, d in self.delays.get(family, {}).items() if self.clock.time() - since >= d]
        return {r: {"alertname": "Down", "labels": {"variant": r}} for r in roles}

    def firing_fingerprints(self):
        return set(self.firing_alerts())


class Receiver:
    """DeliveryGateway double: delivers what is firing, except the roles in `drops`."""

    def __init__(self, world, drops=(), unreadable=False):
        self.world, self.drops, self.unreadable = world, drops, unreadable

    def cursor(self):
        return self.read(0)[0]

    def read(self, after):
        if self.unreadable:
            raise R1Error("receiver unreadable")
        stamp = "2999-01-01T00:00:00+00:00"
        return 0, [
            {"status": "firing", "received_at": stamp, **alert}
            for role, alert in self.world.firing_alerts().items()
            if role not in self.drops
        ]


def run(delays, *, families=("bad_image", "bad_command"), loaded=(CURRENT, CANDIDATE), receiver=None, **world_kwargs):
    clock = Clock()
    world = World(clock, delays, **world_kwargs)
    payload = run_rule_comparison(
        SELECTORS,
        families,
        ("bad_image",),
        injector=world,
        alerts=world,
        loaded_rules=list(loaded),
        max_seconds=100,
        clock=clock,
        quiet_seconds=60,
        benign_watch_seconds=60,
        alert_timeout_seconds=300,
        poll_seconds=10,
        delivery=Receiver(world, **receiver) if receiver is not None else None,
        delivery_timeout_seconds=40,
    )
    return payload, world


BOTH = {"current": 50, "candidate": 20}


def test_ship_reads_both_rules_from_the_same_injection():
    payload, world = run({"bad_image": BOTH, "bad_command": BOTH})

    assert payload["decision"]["verdict"] == "ship"
    assert world.injected == ["bad_image", "bad_command"]
    rules = payload["faults"][0]["rules"]
    assert (rules["current"]["seconds_to_alert"], rules["candidate"]["seconds_to_alert"]) == (50, 20)


@pytest.mark.parametrize("candidate", [{}, {"candidate": 200}], ids=["missed", "late"])
def test_a_critical_fault_missed_or_late_blocks(candidate):
    payload, _ = run({"bad_image": {"current": 50, **candidate}, "bad_command": BOTH})

    assert payload["decision"]["verdict"] == "block"


def test_losing_a_non_critical_fault_the_current_rule_catches_is_revise():
    payload, _ = run({"bad_image": BOTH, "bad_command": {"current": 50}})

    assert payload["decision"]["verdict"] == "revise"


def test_a_critical_fault_the_current_rule_misses_is_reported_without_changing_the_verdict():
    payload, _ = run({"bad_image": {"candidate": 20}, "bad_command": BOTH})

    assert payload["decision"]["verdict"] == "ship"
    assert payload["decision"]["current_rule_gaps"] == ["current rule missed critical fault bad_image"]


def test_current_rule_gaps_cover_critical_faults_only_and_survive_a_block():
    payload, _ = run({"bad_image": {}, "bad_command": {"candidate": 20}})

    assert payload["decision"]["verdict"] == "block"
    assert payload["decision"]["current_rule_gaps"] == ["current rule missed critical fault bad_image"]


def test_a_current_rule_that_covers_the_critical_faults_reports_no_gap():
    payload, _ = run({"bad_image": BOTH, "bad_command": BOTH}, receiver={"drops": ("candidate",)})

    assert payload["decision"]["current_rule_gaps"] == []


def test_noise_on_the_benign_restart_counts_against_the_rule_that_made_it():
    delays = {"bad_image": BOTH, "bad_command": BOTH}

    assert run(delays, noisy_on_restart=("candidate",))[0]["decision"]["verdict"] == "revise"
    assert run(delays, noisy_on_restart=("current",))[0]["decision"]["verdict"] == "ship"


def test_without_a_receiver_delivery_is_reported_as_not_measured():
    payload, _ = run({"bad_image": BOTH, "bad_command": BOTH})

    assert payload["delivery_measured"] is False
    assert payload["faults"][0]["rules"]["candidate"]["delivered"] is None


def test_delivered_notifications_ship_and_are_recorded_per_rule():
    payload, _ = run({"bad_image": BOTH, "bad_command": BOTH}, receiver={})

    assert payload["decision"]["verdict"] == "ship"
    assert [payload["faults"][0]["rules"][r]["delivered"] for r in ("current", "candidate")] == [True, True]


def test_a_candidate_that_fires_on_a_critical_fault_but_is_never_delivered_blocks():
    payload, _ = run({"bad_image": BOTH, "bad_command": BOTH}, receiver={"drops": ("candidate",)})

    assert payload["decision"]["verdict"] == "block"
    assert "not delivered" in payload["decision"]["reasons"][0]
    assert payload["faults"][0]["rules"]["current"]["delivered"] is True


def test_a_rule_that_never_fired_has_no_delivery_reading():
    payload, _ = run({"bad_image": BOTH, "bad_command": {"current": 50}}, receiver={})

    assert payload["faults"][1]["rules"]["candidate"]["delivered"] is None
    assert payload["decision"]["verdict"] == "revise"


def test_an_unreadable_receiver_is_not_measured_and_nothing_is_injected():
    payload, world = run({"bad_image": BOTH, "bad_command": BOTH}, receiver={"unreadable": True})

    assert world.injected == []
    assert payload["decision"]["verdict"] == "inconclusive"


def test_a_failed_recovery_stops_the_run_and_is_never_a_ship():
    payload, world = run({"bad_image": BOTH, "bad_command": BOTH}, broken_recover=True)

    assert world.injected == ["bad_image"]
    assert payload["decision"]["verdict"] == "inconclusive"
    assert payload["faults"][1]["measured"] is False


@pytest.mark.parametrize(
    "loaded",
    [[CURRENT], [CURRENT, CANDIDATE, CANDIDATE], [CURRENT, {**CANDIDATE, "health": "err"}]],
    ids=["absent", "ambiguous", "broken"],
)
def test_a_rule_that_cannot_be_trusted_to_fire_stops_the_run_before_any_injection(loaded):
    with pytest.raises(R1Error, match="candidate rule"):
        run({}, loaded=loaded)


def test_current_and_candidate_must_be_different_rules():
    with pytest.raises(R1Error, match="same rule"):
        resolve_rules({r: RuleSelector.parse("Down") for r in SELECTORS}, [CURRENT])


def test_same_name_with_different_severities_is_refused_because_one_would_inhibit_the_other():
    loaded = [
        {**CURRENT, "labels": {"variant": "current", "severity": "critical"}},
        {**CANDIDATE, "labels": {"variant": "candidate", "severity": "warning"}},
    ]
    with pytest.raises(R1Error, match="rename"):
        resolve_rules(SELECTORS, loaded)


def test_selector_parsing_refuses_what_it_would_misread():
    assert RuleSelector.parse('X{a="1,2", b="3"}').labels == (("a", "1,2"), ("b", "3"))
    with pytest.raises(R1Error):
        RuleSelector.parse('X{a=~"1.*"}')


def test_payload_is_json_serializable():
    json.dumps(run({"bad_image": BOTH, "bad_command": BOTH})[0])
