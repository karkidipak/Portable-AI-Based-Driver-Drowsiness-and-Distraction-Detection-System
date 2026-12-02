"""Send detection events to connected Flutter clients and emergency contact."""

import asyncio
import json
import threading
from datetime import datetime, timezone

from . import notifications

_connections = set()
_loop = None
_lock = threading.Lock()
_latest_event = None
_latest_lock = threading.Lock()


def bind_loop(loop):
    global _loop
    _loop = loop


def register(ws):
    with _lock:
        _connections.add(ws)


def unregister(ws):
    with _lock:
        _connections.discard(ws)


def connection_count():
    with _lock:
        return len(_connections)


def get_latest_event():
    with _latest_lock:
        return None if _latest_event is None else dict(_latest_event)


def clear_latest_event():
    global _latest_event
    with _latest_lock:
        _latest_event = None


def broadcast(event):
    payload = dict(event)
    timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    payload.setdefault("timestamp", timestamp)

    if (
        payload.get("type") == "detection_confirmed"
        and payload.get("confirmed") is True
        and payload.get("event") == "Drowsiness"
    ):
        notifications.handle_detection_event(payload)

    if payload.get("event") == "Drowsiness" and payload.get("type") in (
        "detection_alert",
        "detection_confirmed",
    ):
        global _latest_event
        with _latest_lock:
            _latest_event = dict(payload)

    print(
        "[EVENT] " + str(payload.get("type")) + " "
        + str(payload.get("event")) + " duration="
        + str(payload.get("duration")),
        flush=True,
    )

    if _loop is None:
        return

    with _lock:
        clients = list(_connections)

    for ws in clients:
        try:
            future = asyncio.run_coroutine_threadsafe(ws.send_text(json.dumps(payload)), _loop)

            def remove_failed_client(completed, client=ws):
                try:
                    completed.result()
                except Exception:
                    with _lock:
                        _connections.discard(client)

            future.add_done_callback(remove_failed_client)
        except Exception:
            with _lock:
                _connections.discard(ws)
