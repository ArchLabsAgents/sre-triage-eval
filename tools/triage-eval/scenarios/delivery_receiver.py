#!/usr/bin/env python3
"""Controlled test receiver: records what Alertmanager actually delivers.

The alerts API only says a rule fired. Routing, silences, inhibition or a broken receiver can
still stop the notification, so delivery is measured at the receiving end. Point a webhook_config
of the route under test at POST /alerts.

    python scenarios/delivery_receiver.py --host 0.0.0.0 --port 9099

A runner reads it through DeliveryGateway: take cursor() before the injection, then
wait_for_delivery() before recovering, because an alert that resolves inside group_wait is never
sent.

Keeps fingerprint, status, alert labels and receipt time in memory, no annotations or URLs.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from harness.webhook import WebhookPayloadError, parse_webhook_payload  # noqa: E402
from scenarios.run_continuous_admission import Clock, R1Error, _request_json  # noqa: E402


class DeliveryLog:
    def __init__(self) -> None:
        self._entries: list[dict] = []
        self._lock = threading.Lock()

    def record(self, payload: object) -> int:
        webhook = parse_webhook_payload(payload)
        received_at = datetime.now(timezone.utc).isoformat()
        with self._lock:
            for alert in webhook.raw["alerts"]:
                self._entries.append(
                    {
                        "seq": len(self._entries) + 1,
                        "fingerprint": alert["fingerprint"],
                        "status": alert["status"],
                        "alertname": (alert.get("labels") or {}).get("alertname"),
                        "labels": dict(alert.get("labels") or {}),
                        "receiver": webhook.receiver,
                        "received_at": received_at,
                    }
                )
        return len(webhook.alert_fingerprints)

    def after(self, seq: int) -> dict:
        with self._lock:
            return {"last_seq": len(self._entries), "deliveries": self._entries[max(seq, 0) :]}


@dataclass
class DeliveryGateway:
    receiver_url: str

    def read(self, after: int) -> tuple[int, list[dict]]:
        payload = _request_json(f"{self.receiver_url.rstrip('/')}/deliveries?after={after}")
        try:
            last_seq, entries = int(payload["last_seq"]), list(payload["deliveries"])
        except (KeyError, TypeError, ValueError) as exc:
            raise R1Error("test receiver /deliveries returned an invalid response") from exc
        if last_seq < after:
            raise R1Error("test receiver restarted, its log was lost")
        return last_seq, entries

    def cursor(self) -> int:
        return self.read(0)[0]


def wait_for_delivery(
    gateway: DeliveryGateway,
    cursor: int,
    wanted: dict[str, Callable[[dict], bool]],
    *,
    timeout_seconds: float,
    poll_seconds: float,
    clock: Clock = time,
) -> dict[str, dict | None]:
    """First firing receipt after `cursor` for each key of `wanted`, None if it never arrived.
    Raises R1Error when the receiver cannot be read: that is not measured, never a miss."""
    found: dict[str, dict | None] = {key: None for key in wanted}
    deadline = clock.time() + timeout_seconds
    while True:
        for entry in gateway.read(cursor)[1]:
            if entry.get("status") != "firing":
                continue
            for key, matches in wanted.items():
                if found[key] is None and matches(entry):
                    found[key] = entry
        if all(found.values()) or clock.time() >= deadline:
            return found
        clock.sleep(poll_seconds)


def build_server(host: str, port: int, log: DeliveryLog) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/alerts":
                self._reply(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                count = log.record(json.loads(self.rfile.read(length)))
            except (ValueError, WebhookPayloadError) as exc:
                print(f"[receiver] rejected: {exc}", file=sys.stderr, flush=True)
                self._reply(400, {"error": str(exc)})
                return
            print(f"[receiver] recorded alerts={count}", file=sys.stderr, flush=True)
            self._reply(200, {"recorded": count})

        def do_GET(self) -> None:  # noqa: N802
            url = urlsplit(self.path)
            if url.path != "/deliveries":
                self._reply(404, {"error": "not found"})
                return
            try:
                seq = int(parse_qs(url.query).get("after", ["0"])[0])
            except ValueError:
                self._reply(400, {"error": "'after' must be an integer"})
                return
            self._reply(200, log.after(seq))

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9099)
    args = parser.parse_args(argv)
    server = build_server(args.host, args.port, DeliveryLog())
    print(f"[receiver] listening on {args.host}:{server.server_address[1]}", file=sys.stderr, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
