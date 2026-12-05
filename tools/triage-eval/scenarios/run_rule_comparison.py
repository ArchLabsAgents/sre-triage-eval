#!/usr/bin/env python3
"""Current rule against candidate rule, on the same faults.

Both rules are loaded in Prometheus at the same time and watched through the same injections, so
each pair of readings comes from one fault instance, not from two runs that may differ.

A rule is named by its alert name, plus static rule labels when both share a name:
    --current HighErrors --candidate 'HighErrors{variant="candidate"}'
Matchers are equality only and must be labels the rule itself declares. The alert must keep the
`namespace` label of the app: reads are scoped to that namespace. Silenced or inhibited alerts
are not read, so check that no inhibition rule mutes either one.

What the run does:
1. refuses to start unless each selector matches exactly one loaded, healthy alerting rule and
   the two are different rules (an absent rule would read as a miss);
2. negative controls: a quiet window and a benign restart, read per rule;
3. each family in --families once. The watch lasts until both rules fired or the timeout.

Verdict, in this order:
    block         the candidate missed a critical family, or fired after --max-seconds
    inconclusive  something was not measured, so neither ship nor revise can be claimed
    revise        the candidate alerted on a control, or lost a family the current rule catches
    ship          none of the above

The verdict is about the candidate only. Where the current rule itself misses a critical family,
is late on it or is not delivered, that is listed under `current_rule_gaps`: it never changes the
verdict, it says what is uncovered today whatever is decided about the candidate.

One injection per family: this is evidence about these faults on this deployment, not a rate.
Seconds are counted from the start of the injection to the poll that first saw the alert.

Without --receiver-url the readings come from Alertmanager only and say nothing about delivery.
With it (scenarios/delivery_receiver.py, on the route under test) a rule that fired is also
waited for at the receiver before the fault is recovered, and a notification that never arrived
counts like a miss. --delivery-timeout-seconds must be longer than the route's group_wait, and
longer than its group_interval when both alerts land in the same group. The lateness limit stays
on the alert, not on the receipt: the grouping delay belongs to the route, not to the rule.
seconds_to_alert is the time of the poll that first saw the alert, so it is an upper bound with
up to --poll-seconds of slack. seconds_to_delivery is the receiver's own receipt time. The
difference between the two is not notification latency, and can be negative.

    python scenarios/run_rule_comparison.py --namespace boutique --deployment productcatalogservice \
        --current PodNotReady --candidate PodNotReadyFast --families bad_image bad_command \
        --critical bad_image --max-seconds 300 \
        --alertmanager-url http://127.0.0.1:9093 --prometheus-url http://127.0.0.1:9090 \
        --receiver-url http://127.0.0.1:9099 --out comparison.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from adapters.generic_faults import GENERIC_FAMILIES, GenericFaultInjector  # noqa: E402
from scenarios.delivery_receiver import DeliveryGateway, wait_for_delivery  # noqa: E402
from scenarios.run_continuous_admission import (  # noqa: E402
    AlertGateway,
    Clock,
    HttpAlertGateway,
    R1Error,
    _request_json,
    _scope_alerts_to_namespace,
)
from scenarios.run_portability import (  # noqa: E402
    DEFAULT_ALERT_TIMEOUT_SECONDS,
    DEFAULT_BENIGN_WATCH_MINUTES,
    DEFAULT_POLL_SECONDS,
    DEFAULT_QUIET_MINUTES,
    _settle,
    run_control,
)

UTC = timezone.utc
# Above Alertmanager's default group_interval (5m), the longest a firing alert waits to be sent.
DEFAULT_DELIVERY_TIMEOUT_SECONDS = 6 * 60
ROLES = ("current", "candidate")
SELECTOR = re.compile(r"^(?P<name>[A-Za-z_][A-Za-z0-9_:]*)(?:\{(?P<matchers>.*)\})?$")
MATCHER = re.compile(r'\s*([A-Za-z_][A-Za-z0-9_]*)="([^"]*)"\s*(?:,|$)')


@dataclass(frozen=True)
class RuleSelector:
    alertname: str
    labels: tuple[tuple[str, str], ...] = ()

    @classmethod
    def parse(cls, text: str) -> "RuleSelector":
        match = SELECTOR.match(text.strip())
        if not match:
            raise R1Error(f"not a rule selector: {text!r}")
        body = (match["matchers"] or "").strip()
        labels, position = [], 0
        while position < len(body):
            matcher = MATCHER.match(body, position)
            if not matcher:
                raise R1Error(f'only label="value" matchers are supported: {text!r}')
            labels.append((matcher[1], matcher[2]))
            position = matcher.end()
        return cls(match["name"], tuple(sorted(labels)))

    def matches(self, alertname: str | None, labels: dict) -> bool:
        return alertname == self.alertname and all(labels.get(k) == v for k, v in self.labels)


def prometheus_rules(prometheus_url: str) -> list[dict]:
    payload = _request_json(f"{prometheus_url.rstrip('/')}/api/v1/rules?type=alert")
    try:
        return [rule for group in payload["data"]["groups"] for rule in group["rules"]]
    except (KeyError, TypeError) as exc:
        raise R1Error("Prometheus returned an invalid response for /api/v1/rules") from exc


def resolve_rules(selectors: dict[str, RuleSelector], loaded: list[dict]) -> dict[str, dict]:
    """The one loaded rule behind each selector, with its expression, as evidence of what ran."""
    resolved: dict[str, dict] = {}
    indexes: dict[str, int] = {}
    for role, selector in selectors.items():
        found = [
            (i, rule)
            for i, rule in enumerate(loaded)
            if selector.matches(rule.get("name"), rule.get("labels") or {})
        ]
        if len(found) != 1:
            raise R1Error(f"{role} rule {selector} matches {len(found)} loaded alerting rules, need exactly 1")
        indexes[role], rule = found[0]
        if rule.get("health") == "err":
            raise R1Error(f"{role} rule {selector} fails to evaluate: {rule.get('lastError')}")
        resolved[role] = {k: rule.get(k) for k in ("name", "query", "duration", "labels")}
    if indexes["current"] == indexes["candidate"]:
        raise R1Error("current and candidate resolve to the same rule")
    current, candidate = resolved["current"], resolved["candidate"]
    severities = {(r["labels"] or {}).get("severity") for r in (current, candidate)}
    # kube-prometheus-stack inhibits the lower severity of a same-named alert, and an inhibited
    # alert is not read: it would be recorded as a miss.
    if current["name"] == candidate["name"] and len(severities) > 1:
        raise R1Error("same alert name with different severities: rename the candidate alert for the run")
    return resolved


@dataclass
class RuleReading:
    fired: bool = False
    seconds_to_alert: float | None = None
    on_time: bool = False
    # None: delivery was not measured, or the rule never fired so there was nothing to deliver.
    delivered: bool | None = None
    # Receiver clock against this host's clock: evidence, not part of the verdict.
    seconds_to_delivery: float | None = None

    @property
    def caught(self) -> bool:
        return self.on_time and self.delivered is not False


@dataclass
class FaultComparison:
    family: str
    critical: bool
    measured: bool = False
    rules: dict[str, RuleReading] = field(default_factory=dict)
    recovered: bool = False
    recover_detail: dict | None = None
    settle: dict = field(default_factory=dict)
    inject_started_at: str | None = None
    error: str | None = None


def _watch_fault(
    result: FaultComparison,
    selectors: dict[str, RuleSelector],
    *,
    injector: GenericFaultInjector,
    alerts: AlertGateway,
    clock: Clock,
    max_seconds: float,
    timeout_seconds: float,
    poll_seconds: float,
    delivery: DeliveryGateway | None = None,
    delivery_timeout_seconds: float = DEFAULT_DELIVERY_TIMEOUT_SECONDS,
) -> None:
    before = alerts.firing_alerts()
    already = [r for r, s in selectors.items() if any(s.matches(a["alertname"], a["labels"]) for a in before.values())]
    if already:
        result.error = f"already firing before the injection: {already}"
        return
    cursor = 0
    if delivery is not None:
        try:
            cursor = delivery.cursor()
        except Exception as exc:  # noqa: BLE001 - an unreadable receiver is not measured, and not injected
            result.error = f"{type(exc).__name__}: {exc}"
            return
    receipts: dict[str, dict | None] = {}
    result.inject_started_at = datetime.now(UTC).isoformat()
    started = clock.time()
    first_seen: dict[str, float] = {}
    try:
        injector.inject(result.family)
        deadline = started + timeout_seconds
        while True:
            firing = alerts.firing_alerts()
            for role, selector in selectors.items():
                if role not in first_seen and any(
                    selector.matches(a["alertname"], a["labels"]) for a in firing.values()
                ):
                    first_seen[role] = clock.time() - started
            if len(first_seen) == len(selectors) or clock.time() >= deadline:
                break
            clock.sleep(min(poll_seconds, max(0.0, deadline - clock.time())))
        if delivery is not None and first_seen:
            # Before the recovery: an alert that resolves inside group_wait is never sent.
            receipts = wait_for_delivery(
                delivery,
                cursor,
                {r: (lambda d, s=selectors[r]: s.matches(d.get("alertname"), d.get("labels") or {})) for r in first_seen},
                timeout_seconds=delivery_timeout_seconds,
                poll_seconds=poll_seconds,
                clock=clock,
            )
        result.measured = True
    except Exception as exc:  # noqa: BLE001 - recorded, never crashes the run
        result.error = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            result.recover_detail = injector.recover()
            result.recovered = True
        except Exception as exc:  # noqa: BLE001
            recover_error = f"recover {type(exc).__name__}: {exc}"
            result.error = f"{result.error}; {recover_error}" if result.error else recover_error
    # A silent fault that took the pods down while watched was a different fault.
    if (result.recover_detail or {}).get("ready_before_recovery") is False:
        result.measured = False
        result.error = result.error or "pods were not ready while the silent fault was watched"
    if result.measured:
        for role in selectors:
            seconds = first_seen.get(role)
            result.rules[role] = RuleReading(
                fired=seconds is not None,
                seconds_to_alert=seconds,
                on_time=seconds is not None and seconds <= max_seconds,
            )
            if delivery is not None and seconds is not None:
                receipt = receipts.get(role)
                result.rules[role].delivered = receipt is not None
                if receipt is not None:
                    sent = datetime.fromisoformat(receipt["received_at"]) - datetime.fromisoformat(result.inject_started_at)
                    result.rules[role].seconds_to_delivery = sent.total_seconds()


def _shortfall(reading: RuleReading) -> str:
    if not reading.fired:
        return "missed"
    if not reading.on_time:
        return "was late on"
    return "fired but was not delivered on"


def decide(controls: list[dict], faults: list[FaultComparison]) -> dict:
    blocking, revising, unmeasured, current_rule_gaps = [], [], [], []
    for control in controls:
        if control["verdict"] == "not_measured":
            unmeasured.append(f"control {control['name']}")
        elif control["alerted"]["candidate"]:
            revising.append(f"candidate alerted on control {control['name']}")
    for fault in faults:
        if not fault.measured:
            unmeasured.append(f"fault {fault.family}")
            continue
        current, candidate = fault.rules["current"], fault.rules["candidate"]
        if fault.critical and not current.caught:
            current_rule_gaps.append(f"current rule {_shortfall(current)} critical fault {fault.family}")
        if candidate.caught:
            continue
        what = _shortfall(candidate)
        if fault.critical:
            blocking.append(f"candidate {what} critical fault {fault.family}")
        elif current.caught:
            revising.append(f"candidate {what} {fault.family}, which the current rule catches in time")
    if blocking:
        verdict, reasons = "block", blocking + revising
    elif unmeasured or not controls or not faults:
        verdict, reasons = "inconclusive", [f"not measured: {item}" for item in unmeasured] + revising
    elif revising:
        verdict, reasons = "revise", revising
    else:
        verdict, reasons = "ship", []
    return {
        "verdict": verdict,
        "reasons": reasons,
        "not_measured": unmeasured,
        "current_rule_gaps": current_rule_gaps,
    }


def run_rule_comparison(
    selectors: dict[str, RuleSelector],
    families: tuple[str, ...],
    critical: tuple[str, ...],
    *,
    injector: GenericFaultInjector,
    alerts: AlertGateway,
    loaded_rules: list[dict],
    max_seconds: float,
    clock: Clock = time,
    quiet_seconds: float = DEFAULT_QUIET_MINUTES * 60,
    benign_watch_seconds: float = DEFAULT_BENIGN_WATCH_MINUTES * 60,
    alert_timeout_seconds: float = DEFAULT_ALERT_TIMEOUT_SECONDS,
    poll_seconds: float = DEFAULT_POLL_SECONDS,
    delivery: DeliveryGateway | None = None,
    delivery_timeout_seconds: float = DEFAULT_DELIVERY_TIMEOUT_SECONDS,
    out_path: Path | None = None,
) -> dict:
    # Everything that can be refused is refused before the cluster is touched.
    if not families or len(set(families)) != len(families):
        raise R1Error(f"families must be a non-empty list without repeats: {families}")
    if not critical or not set(critical) <= set(families):
        raise R1Error(f"critical must name at least one of the injected families: {critical}")
    if not 0 < max_seconds <= alert_timeout_seconds:
        raise R1Error("max_seconds must be positive and not longer than the alert timeout")
    payload: dict = {
        "complete": False,
        "started_at": datetime.now(UTC).isoformat(),
        "rules": resolve_rules(selectors, loaded_rules),
        "critical": sorted(critical),
        "max_seconds": max_seconds,
        "alert_timeout_seconds": alert_timeout_seconds,
        "poll_seconds": poll_seconds,
        "delivery_measured": delivery is not None,
        "delivery_timeout_seconds": delivery_timeout_seconds if delivery is not None else None,
        "injections_per_family": 1,
        "controls": [],
        "faults": [],
    }
    faults = [FaultComparison(family=f, critical=f in critical) for f in families]

    def _write() -> None:
        payload["faults"] = [asdict(f) for f in faults]
        payload["decision"] = decide(payload["controls"], faults)
        if out_path is None:
            return
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, out_path)

    target = injector.prepare()
    payload["target"] = target
    _scope_alerts_to_namespace(alerts, target["app_namespace"])
    try:
        for name, watch, stimulus in (
            ("quiet", quiet_seconds, None),
            ("benign_restart", benign_watch_seconds, injector.benign_restart),
        ):
            print(f"[comparison] control name={name}", file=sys.stderr, flush=True)
            control = run_control(
                name, alerts=alerts, clock=clock, watch_seconds=watch, poll_seconds=poll_seconds, stimulus=stimulus
            )
            record = asdict(control)
            record["alerted"] = {
                role: any(s.matches(a["alertname"], a["labels"]) for a in control.unexpected_alerts)
                for role, s in selectors.items()
            }
            payload["controls"].append(record)
            _write()

        for result in faults:
            settle = _settle(alerts, clock, poll_seconds)
            result.settle = asdict(settle)
            if not settle.settled:
                result.error = f"app never settled: {settle.signals or settle.last_dirty}"
                _write()
                continue
            print(f"[comparison] inject family={result.family}", file=sys.stderr, flush=True)
            _watch_fault(
                result,
                selectors,
                injector=injector,
                alerts=alerts,
                clock=clock,
                max_seconds=max_seconds,
                timeout_seconds=alert_timeout_seconds,
                poll_seconds=poll_seconds,
                delivery=delivery,
                delivery_timeout_seconds=delivery_timeout_seconds,
            )
            _write()
            print(f"[comparison] done {result}", file=sys.stderr, flush=True)
            if result.inject_started_at and not result.recovered:
                # The app may still be broken: no further injection on top of it.
                break
        payload["complete"] = True
    finally:
        try:
            payload["cleanup"] = injector.cleanup()
        except Exception as exc:  # noqa: BLE001 - recorded; the readings already stand
            payload["cleanup"] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"[comparison] cleanup_error {payload['cleanup']}", file=sys.stderr, flush=True)
        payload["finished_at"] = datetime.now(UTC).isoformat()
        _write()
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--namespace", required=True, help="namespace of the app that is already running")
    parser.add_argument("--deployment", required=True, help="the one deployment the run may patch")
    parser.add_argument("--current", required=True, help="selector of the rule in use")
    parser.add_argument("--candidate", required=True, help="selector of the rule you want to ship")
    parser.add_argument("--families", nargs="+", required=True, choices=sorted(GENERIC_FAMILIES))
    parser.add_argument("--critical", nargs="+", required=True, choices=sorted(GENERIC_FAMILIES))
    parser.add_argument("--max-seconds", type=float, required=True, help="an alert after this is late")
    parser.add_argument("--alertmanager-url", required=True)
    parser.add_argument("--prometheus-url", required=True)
    parser.add_argument("--receiver-url", help="test receiver on the route under test; measures delivery")
    parser.add_argument("--delivery-timeout-seconds", type=float, default=DEFAULT_DELIVERY_TIMEOUT_SECONDS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quiet-minutes", type=float, default=DEFAULT_QUIET_MINUTES)
    parser.add_argument("--benign-watch-minutes", type=float, default=DEFAULT_BENIGN_WATCH_MINUTES)
    parser.add_argument("--alert-timeout-seconds", type=float, default=DEFAULT_ALERT_TIMEOUT_SECONDS)
    parser.add_argument("--poll-seconds", type=float, default=DEFAULT_POLL_SECONDS)
    args = parser.parse_args(argv)

    payload = run_rule_comparison(
        {role: RuleSelector.parse(getattr(args, role)) for role in ROLES},
        tuple(args.families),
        tuple(args.critical),
        injector=GenericFaultInjector(args.namespace, args.deployment),
        alerts=HttpAlertGateway(args.alertmanager_url, args.prometheus_url),
        loaded_rules=prometheus_rules(args.prometheus_url),
        max_seconds=args.max_seconds,
        quiet_seconds=args.quiet_minutes * 60,
        benign_watch_seconds=args.benign_watch_minutes * 60,
        alert_timeout_seconds=args.alert_timeout_seconds,
        poll_seconds=args.poll_seconds,
        delivery=DeliveryGateway(args.receiver_url) if args.receiver_url else None,
        delivery_timeout_seconds=args.delivery_timeout_seconds,
        out_path=args.out,
    )
    print(json.dumps(payload["decision"], indent=2, sort_keys=True))
    return 2 if payload["decision"]["verdict"] == "inconclusive" else 0


if __name__ == "__main__":
    sys.exit(main())
