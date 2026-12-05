"""Notification delivery read at a controlled test receiver, not at the alerts API."""

from __future__ import annotations

import threading

import pytest

from scenarios.delivery_receiver import DeliveryGateway, DeliveryLog, build_server, wait_for_delivery
from scenarios.run_continuous_admission import R1Error, _request_json


class Clock:
    now = 0.0

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def _payload(variant, status="firing"):
    return {
        "groupKey": "g",
        "status": status,
        "receiver": "test",
        "alerts": [
            {"fingerprint": f"fp-{variant}", "status": status, "labels": {"alertname": "Down", "variant": variant}}
        ],
    }


@pytest.fixture
def url():
    server = build_server("127.0.0.1", 0, DeliveryLog())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _post(url, payload):
    _request_json(f"{url}/alerts", method="POST", payload=payload)


def _wait(url, cursor):
    wanted = {v: (lambda d, v=v: d["labels"].get("variant") == v) for v in ("current", "candidate")}
    return wait_for_delivery(
        DeliveryGateway(url), cursor, wanted, timeout_seconds=30, poll_seconds=5, clock=Clock()
    )


def test_each_rule_is_delivered_or_not_on_its_own(url):
    cursor = DeliveryGateway(url).cursor()
    _post(url, _payload("candidate"))

    found = _wait(url, cursor)

    assert found["current"] is None
    assert found["candidate"]["fingerprint"] == "fp-candidate" and found["candidate"]["received_at"]


def test_old_and_resolved_notifications_do_not_count(url):
    _post(url, _payload("current"))
    cursor = DeliveryGateway(url).cursor()
    _post(url, _payload("candidate", status="resolved"))

    assert _wait(url, cursor) == {"current": None, "candidate": None}


def test_an_unreadable_or_restarted_receiver_raises_instead_of_reporting_a_miss(url):
    with pytest.raises(R1Error):
        _wait("http://127.0.0.1:1", 0)
    with pytest.raises(R1Error, match="restarted"):
        _wait(url, 3)


def test_a_malformed_notification_is_rejected_and_not_recorded(url):
    with pytest.raises(R1Error):
        _post(url, {"alerts": []})
    assert DeliveryGateway(url).cursor() == 0
