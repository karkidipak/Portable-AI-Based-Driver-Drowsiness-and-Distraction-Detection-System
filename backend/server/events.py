"""Send detection events to connected Flutter clients and emergency contact."""

import asyncio
import json
import math
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timedelta, timezone

from . import config, hardware, notifications
from .history_store import EventStore

_event_store = EventStore()
_connections = set()
_loop = None
_lock = threading.Lock()
_latest_event = None
_latest_lock = threading.Lock()
_monitoring_lock = threading.Lock()
_history = deque(maxlen=3600)
_external_source_last_seen = 0.0
_external_source_timeout = 2.0
_history_window = timedelta(seconds=60)
_monitoring_state = {
    "face_detected": False,
    "face_box": None,
    "face_confidence": None,
    "eye_landmarks_available": False,
    "left_ear": None,
    "right_ear": None,
    "eye_signal": None,
    "eye_closure_duration": 0.0,
    "drowsiness_detected": False,
    "drowsiness_count": _event_store.count_drowsiness_events(),
    "eye_closure_episode_id": None,
    "distraction_detected": False,
    "distraction_count": 0,
    "phone_detected": False,
    "phone_confidence": None,
    "phone_box": None,
    "head_pose": None,
    "camera_active": False,
    "timestamp": None,
    "detection_status": "starting",
}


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


def get_monitoring_state():
    with _monitoring_lock:
        return dict(_monitoring_state)


def configure_event_store(store):
    """Replace the persistent store and synchronize the displayed count."""
    global _event_store
    with _monitoring_lock:
        _event_store = store
        _monitoring_state["drowsiness_count"] = store.count_drowsiness_events()


def get_history(limit=120):
    with _monitoring_lock:
        _prune_history()
        return [dict(item) for item in list(_history)[-limit:]]


def get_saved_drowsiness_events(limit=3600):
    return _event_store.list_drowsiness_events(limit)


def get_drowsiness_count():
    return _event_store.count_drowsiness_events()


def _prune_history():
    cutoff = datetime.now(timezone.utc) - _history_window
    while _history:
        timestamp = _history[0].get("timestamp")
        try:
            sample_time = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except (AttributeError, TypeError, ValueError):
            _history.popleft()
            continue
        if sample_time >= cutoff:
            break
        _history.popleft()


def clear_latest_event():
    global _latest_event
    with _latest_lock:
        _latest_event = None


def broadcast(event, source="internal"):
    global _monitoring_state, _external_source_last_seen
    payload = dict(event)
    timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    payload.setdefault("timestamp", timestamp)
    confirmed_event = None
    phone_alert = None

    with _monitoring_lock:
        now = time.monotonic()
        if source == "external":
            _external_source_last_seen = now
        elif now - _external_source_last_seen < _external_source_timeout:
            return

        if payload.get("type") in ("eye_signal", "monitoring_update"):
            ear = payload.get("ear")
            if ear is None:
                ear = payload.get("eye_signal")
            try:
                ear = float(ear)
                valid_ear = math.isfinite(ear)
            except (TypeError, ValueError):
                ear = None
                valid_ear = False
            try:
                closure_duration = float(payload.get("eye_closure_duration") or 0.0)
            except (TypeError, ValueError):
                closure_duration = 0.0
            if not math.isfinite(closure_duration):
                closure_duration = 0.0
            drowsiness_detected = bool(
                payload.get("drowsiness_detected")
                and payload.get("face_detected")
                and payload.get("eye_landmarks_available")
                and valid_ear
                and closure_duration >= config.EYE_CLOSED_SECONDS
            )
            distraction_detected = bool(payload.get("distraction_detected"))
            phone_detected = bool(payload.get("phone_detected"))
            if phone_detected and not _monitoring_state["phone_detected"]:
                phone_alert = {
                    "type": "detection_alert",
                    "event": "Phone detected",
                    "status": "active",
                    "confirmed": False,
                    "details": "YOLO detected a phone object; this does not confirm phone use.",
                    "timestamp": payload["timestamp"],
                    "phone_detected": True,
                    "phone_confidence": payload.get("phone_confidence"),
                    "phone_box": payload.get("phone_box"),
                }
            was_drowsy = _monitoring_state["drowsiness_detected"]
            episode_id = payload.get("eye_closure_episode_id")
            if drowsiness_detected:
                episode_id = str(
                    episode_id
                    or _monitoring_state["eye_closure_episode_id"]
                    or uuid.uuid4()
                )
                if not was_drowsy:
                    try:
                        event_time = datetime.fromisoformat(
                            payload["timestamp"].replace("Z", "+00:00")
                        )
                    except (KeyError, AttributeError, TypeError, ValueError):
                        event_time = datetime.now(timezone.utc)
                    record, inserted = _event_store.save_drowsiness_event(
                        episode_id=episode_id,
                        timestamp=event_time,
                        eye_closure_duration=closure_duration,
                        ear=ear,
                    )
                    if inserted:
                        confirmed_event = {
                            "type": "detection_confirmed",
                            "event": record["event_type"],
                            "status": record["status"],
                            "confirmed": True,
                            "event_id": record["event_id"],
                            "episode_id": record["episode_id"],
                            "event_description": record["event_description"],
                            "duration": record["eye_closure_duration"],
                            "ear": record["ear"],
                            "severity": record["severity"],
                            "timestamp": record["timestamp"],
                            "details": record["event_description"],
                        }
                drowsiness_count = _event_store.count_drowsiness_events()
            else:
                episode_id = None
                drowsiness_count = _event_store.count_drowsiness_events()
            if distraction_detected and not _monitoring_state["distraction_detected"]:
                _monitoring_state["distraction_count"] += 1
            _monitoring_state["drowsiness_count"] = drowsiness_count
            payload["drowsiness_detected"] = drowsiness_detected
            payload["drowsiness_count"] = drowsiness_count
            payload["distraction_count"] = _monitoring_state["distraction_count"]
            payload["eye_closure_episode_id"] = episode_id
            _monitoring_state = {
                **_monitoring_state,
                "face_detected": bool(payload.get("face_detected")),
                "face_box": payload.get("face_box"),
                "face_confidence": payload.get("face_confidence"),
                "eye_landmarks_available": bool(
                    payload.get("eye_landmarks_available")
                ),
                "left_ear": payload.get("left_ear"),
                "right_ear": payload.get("right_ear"),
                "eye_signal": payload.get("eye_signal"),
                "eye_closure_duration": closure_duration,
                "drowsiness_detected": drowsiness_detected,
                "eye_closure_episode_id": episode_id,
                "distraction_detected": distraction_detected,
                "phone_detected": phone_detected,
                "phone_confidence": payload.get("phone_confidence"),
                "phone_box": payload.get("phone_box"),
                "head_pose": payload.get("head_pose"),
                "camera_active": bool(payload.get("camera_active")),
                "timestamp": payload["timestamp"],
                "detection_status": payload.get("detection_status", "monitoring"),
            }
            yawn_detected = bool(
                payload.get("mouth_status", "").startswith("OPEN")
                and float(payload.get("mouth_open_duration") or 0.0) >= config.YAWN_SECONDS
            )
            hardware.update_alert(
                drowsiness=drowsiness_detected or yawn_detected,
                distraction=distraction_detected,
                phone=phone_detected,
            )
            _history.append(dict(payload))
            _prune_history()
        elif payload.get("type") in ("detection_alert", "detection_confirmed"):
            for key in (
                "face_detected",
                "face_box",
                "face_confidence",
                "eye_landmarks_available",
                "left_ear",
                "right_ear",
                "eye_signal",
                "eye_closure_duration",
                "drowsiness_detected",
                "drowsiness_count",
                "distraction_detected",
                "distraction_count",
                "phone_detected",
                "phone_confidence",
                "phone_box",
                "head_pose",
                "camera_active",
                "detection_status",
            ):
                payload.setdefault(key, _monitoring_state[key])
            _history.append(dict(payload))
            _prune_history()

    if confirmed_event is not None:
        broadcast(confirmed_event, source=source)
    if phone_alert is not None:
        broadcast(phone_alert, source=source)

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

    if payload.get("type") in ("eye_signal", "monitoring_update"):
        print(
            "[EVENT] %s camera=%s face=%s eye_landmarks=%s eye_valid=%s "
            "eye_signal=%s closure=%.2fs drowsiness=%s (%s) "
            "distraction=%s (%s) head_pose=%s status=%s"
            % (
                payload["type"],
                payload.get("camera_active", False),
                payload.get("face_detected", False),
                payload.get("eye_landmarks_available", False),
                payload.get("eye_signal") is not None,
                payload.get("eye_signal"),
                float(payload.get("eye_closure_duration") or 0.0),
                payload.get("drowsiness_detected", False),
                payload.get("drowsiness_count", 0),
                payload.get("distraction_detected", False),
                payload.get("distraction_count", 0),
                payload.get("head_pose"),
                payload.get("detection_status", "unknown"),
            ),
            flush=True,
        )
    else:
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
