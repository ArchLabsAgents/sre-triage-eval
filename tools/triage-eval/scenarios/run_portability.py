#!/usr/bin/env python3
"""Portability run: do injection and detection work on an app this repo did not prepare?

One deployment of an application that is already running, three kinds of evidence:

1. quiet control: nothing is injected for --quiet-minutes; no alert may fire in the namespace.
2. benign-change control: the deployment is restarted (a normal rollout, not a fault); no alert
   may fire. A rule that pages on every deploy fails here, not in the quiet window.
3. faults: each family in adapters/generic_faults.py is injected once, with the same observation
   rules as the detectability pass (namespace-scoped alerts, the app settled before every
   injection, recovery read back). The record carries which rule fired and how long it took.

The output is a single JSON file that says, per control and per fault, what was observed. It is
not an admission run and not a score: one injection per family, on one deployment. Its job is to
answer "can this be run here at all, and what did it cost to install", before anyone promises a
proof in a cluster they have not seen.

    python scenarios/run_portability.py --namespace boutique --deployment productcatalogservice \
        --alertmanager-url http://127.0.0.1:9093 --prometheus-url http://127.0.0.1:9090 \
        --out portability.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from adapters.generic_faults import DEFAULT_FAMILIES, GENERIC_FAMILIES, GenericFaultInjector  # noqa: E402
from scenarios.run_continuous_admission import (  # noqa: E402
    AlertGateway,
    Clock,
    HttpAlertGateway,
    PRE_ENTRY_MAX_OVERRUN_MINUTES,
    PRE_ENTRY_SETTLE_LEAD_MINUTES,
    PRE_ENTRY_STABLE_MINUTES,
    R1Error,
    _collect_new_alerts,
    _scope_alerts_to_namespace,
    _wait_for_app_settled,
)
from scenarios.run_detectability import run_r1a  # noqa: E402

UTC = timezone.utc
DEFAULT_QUIET_MINUTES = 10.0
# Longer than the longest `for:` of the pod-level symptom rules (2m), so a rule that would fire on
# a restart has time to leave pending.
DEFAULT_BENIGN_WATCH_MINUTES = 5.0
DEFAULT_ALERT_TIMEOUT_SECONDS = 10 * 60
DEFAULT_POLL_SECONDS = 15.0
# kube-prometheus meta-alerts: they exist to drive inhibition, carry severity "none" and are
# routed to a null receiver by the chart. HttpAlertGateway already drops Watchdog. InfoInhibitor
# fires whenever an info-severity alert is pending or firing in the namespace, for example
# CPUThrottlingHigh on a pod that just started. Measured on the second Online Boutique run: the
# benign restart was scored "alerted" on InfoInhibitor alone. An app with no CPU limits never
# shows it, which is why HotelReservation never did. Ignored alerts are still written to the
# output, so the run says what it dropped.
META_ALERTNAMES = frozenset({"InfoInhibitor"})


class MetaAlertFilter:
    """An AlertGateway that hides meta-alerts from firing reads and remembers what it hid. The
    settle gate (unsettled_signals) is passed through untouched: an info alert still pending
    keeps the app unsettled, which is the conservative reading."""

    def __init__(self, inner: AlertGateway, ignored: frozenset[str] = META_ALERTNAMES) -> None:
        self._inner = inner
        self._ignored = ignored
        self.dropped: dict[str, dict] = {}

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __setattr__(self, name, value):
        # `namespace` is set from outside (_scope_alerts_to_namespace) and belongs to the inner
        # gateway, which is the one that filters by it.
        if name.startswith("_") or name == "dropped":
            object.__setattr__(self, name, value)
        else:
            setattr(self._inner, name, value)

    def firing_alerts(self) -> dict[str, dict]:
        kept: dict[str, dict] = {}
        for fingerprint, detail in self._inner.firing_alerts().items():
            if detail.get("alertname") in self._ignored:
                self.dropped[fingerprint] = detail
            else:
                kept[fingerprint] = detail
        return kept

    def firing_fingerprints(self) -> set[str]:
        return set(self.firing_alerts())


@dataclass
class ControlResult:
    name: str
    verdict: str = "not_measured"  # "quiet" | "alerted" | "not_measured"
    watched_seconds: float = 0.0
    unexpected_alerts: list[dict] = field(default_factory=list)
    settle: dict = field(default_factory=dict)
    detail: dict = field(default_factory=dict)
    error: str | None = None


def _settle(alerts: AlertGateway, clock: Clock, poll_seconds: float):
    now = clock.time()
    return _wait_for_app_settled(
        alerts,
        clock,
        not_before=now,
        deadline=now + (PRE_ENTRY_SETTLE_LEAD_MINUTES + PRE_ENTRY_MAX_OVERRUN_MINUTES) * 60,
        stable_seconds=PRE_ENTRY_STABLE_MINUTES * 60,
        poll_seconds=poll_seconds,
    )


def run_control(
    name: str,
    *,
    alerts: AlertGateway,
    clock: Clock,
    watch_seconds: float,
    poll_seconds: float,
    stimulus=None,
) -> ControlResult:
    """Settle, optionally apply a non-fault stimulus, then watch: any alert firing in the scoped
    namespace that was not firing at the baseline makes the control "alerted"."""
    result = ControlResult(name=name)
    settle = _settle(alerts, clock, poll_seconds)
    result.settle = asdict(settle)
    if not settle.settled:
        result.error = f"app never settled before the control: {settle.signals or settle.last_dirty}"
        return result
    baseline = alerts.firing_fingerprints()
    try:
        if stimulus is not None:
            result.detail = stimulus() or {}
    except Exception as exc:  # noqa: BLE001 - a control whose stimulus failed is not measured
        result.error = f"{type(exc).__name__}: {exc}"
        return result
    started = clock.time()
    seen, _first_at = _collect_new_alerts(alerts, baseline, started + watch_seconds, clock, poll_seconds)
    result.watched_seconds = clock.time() - started
    result.unexpected_alerts = [
        {"fingerprint": fp, "alertname": d.get("alertname"), "labels": d.get("labels", {})}
        for fp, d in sorted(seen.items())
    ]
    result.verdict = "alerted" if seen else "quiet"
    return result


def _seconds_between(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()


def summarize(controls: list[ControlResult], families: list) -> dict:
    """Portable means: every control measured and quiet, every fault injected and recovered with
    a verdict. A fault nobody alerted on is a finding about the rules, not a portability failure."""
    controls_ok = all(c.verdict == "quiet" for c in controls)
    faults_measured = all(f.injected and f.recovered and f.verdict != "not_measured" and not f.error for f in families)
    return {
        "controls_quiet": controls_ok,
        "faults_measured": faults_measured,
        "portable": bool(controls) and bool(families) and controls_ok and faults_measured,
        "detected": sorted(f.family for f in families if f.verdict == "detected"),
        "not_detected": sorted(f.family for f in families if f.verdict == "not_detected"),
        "not_measured": sorted(f.family for f in families if f.verdict == "not_measured" or f.error),
    }


def run_portability(
    families: tuple[str, ...],
    *,
    injector: GenericFaultInjector,
    alerts: AlertGateway,
    clock: Clock = time,
    quiet_seconds: float = DEFAULT_QUIET_MINUTES * 60,
    benign_watch_seconds: float = DEFAULT_BENIGN_WATCH_MINUTES * 60,
    alert_timeout_seconds: float = DEFAULT_ALERT_TIMEOUT_SECONDS,
    poll_seconds: float = DEFAULT_POLL_SECONDS,
    out_path: Path | None = None,
) -> dict:
    started_at = datetime.now(UTC).isoformat()
    alerts = MetaAlertFilter(alerts)
    payload: dict = {
        "complete": False,
        "started_at": started_at,
        "controls": [],
        "families": [],
        "ignored_alertnames": sorted(META_ALERTNAMES),
        "ignored_alerts": [],
    }

    def _write() -> None:
        if out_path is None:
            return
        payload["ignored_alerts"] = [
            {"fingerprint": fp, "alertname": d.get("alertname"), "labels": d.get("labels", {})}
            for fp, d in sorted(alerts.dropped.items())
        ]
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, out_path)

    target = injector.prepare()
    payload["target"] = target
    _scope_alerts_to_namespace(alerts, target["app_namespace"])

    controls: list[ControlResult] = []
    for name, watch, stimulus in (
        ("quiet", quiet_seconds, None),
        ("benign_restart", benign_watch_seconds, injector.benign_restart),
    ):
        print(f"[portability] control_start name={name} watch_seconds={watch}", file=sys.stderr, flush=True)
        control = run_control(
            name, alerts=alerts, clock=clock, watch_seconds=watch, poll_seconds=poll_seconds, stimulus=stimulus
        )
        controls.append(control)
        payload["controls"] = [asdict(c) for c in controls]
        _write()
        print(f"[portability] control_done name={name} verdict={control.verdict} error={control.error}", file=sys.stderr, flush=True)

    results = run_r1a(
        families,
        injector=injector,
        alerts=alerts,
        clock=clock,
        alert_timeout_seconds=alert_timeout_seconds,
        poll_seconds=poll_seconds,
        out_path=None,
    )
    payload["families"] = [
        {**asdict(r), "seconds_to_alert": _seconds_between(r.inject_started_at, r.alert_observed_at)} for r in results
    ]
    payload["summary"] = summarize(controls, results)
    payload["finished_at"] = datetime.now(UTC).isoformat()
    payload["complete"] = True
    _write()
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--namespace", required=True, help="namespace of the app that is already running")
    parser.add_argument("--deployment", required=True, help="the one deployment the run may patch")
    parser.add_argument("--alertmanager-url", required=True)
    parser.add_argument("--prometheus-url", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--families", nargs="+", choices=sorted(GENERIC_FAMILIES), default=list(DEFAULT_FAMILIES))
    parser.add_argument("--quiet-minutes", type=float, default=DEFAULT_QUIET_MINUTES)
    parser.add_argument("--benign-watch-minutes", type=float, default=DEFAULT_BENIGN_WATCH_MINUTES)
    parser.add_argument("--alert-timeout-seconds", type=float, default=DEFAULT_ALERT_TIMEOUT_SECONDS)
    parser.add_argument("--poll-seconds", type=float, default=DEFAULT_POLL_SECONDS)
    args = parser.parse_args(argv)

    payload = run_portability(
        tuple(args.families),
        injector=GenericFaultInjector(args.namespace, args.deployment),
        alerts=HttpAlertGateway(args.alertmanager_url, args.prometheus_url),
        quiet_seconds=args.quiet_minutes * 60,
        benign_watch_seconds=args.benign_watch_minutes * 60,
        alert_timeout_seconds=args.alert_timeout_seconds,
        poll_seconds=args.poll_seconds,
        out_path=args.out,
    )
    print(json.dumps(payload["summary"], indent=2, sort_keys=True))
    if not payload["summary"]["portable"]:
        raise R1Error(f"portability run did not pass: {payload['summary']}")


if __name__ == "__main__":
    main()
