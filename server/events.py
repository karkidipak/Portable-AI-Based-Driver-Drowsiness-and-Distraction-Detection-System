"""WebSocket registry for pushing warning events to connected dashboards.

The detection worker runs in a plain thread, so events are handed back to the
asyncio loop with run_coroutine_threadsafe.
"""

import asyncio
import json
import threading
from datetime import datetime, timezone

_connections = set()
_loop = None
_lock = threading.Lock()


def bind_loop(loop):
    global _loop
    _loop = loop


def register(websocket):
    with _lock:
        _connections.add(websocket)


def unregister(websocket):
    with _lock:
        _connections.discard(websocket)


def connection_count():
    with _lock:
        return len(_connections)


def _snapshot():
    with _lock:
        return list(_connections)


def broadcast(event):
    """Fan an event out to every dashboard. Safe to call from any thread."""
    if _loop is None:
        return
    payload = dict(event)
    payload.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
    message = json.dumps(payload)

    dead = []
    for websocket in _snapshot():
        try:
            asyncio.run_coroutine_threadsafe(websocket.send_text(message), _loop)
        except Exception:
            dead.append(websocket)

    for websocket in dead:
        unregister(websocket)
