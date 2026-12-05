"""Persistent storage for confirmed driver-monitoring events."""

import math
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import config


class EventStore:
    def __init__(self, path=None):
        self.path = Path(path or config.HISTORY_DB_PATH)
        self._lock = threading.Lock()
        self._initialize()

    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            connection = self._connect()
            try:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS drowsiness_events (
                        event_id TEXT PRIMARY KEY,
                        episode_id TEXT NOT NULL UNIQUE,
                        event_type TEXT NOT NULL,
                        event_description TEXT NOT NULL,
                        event_date TEXT NOT NULL,
                        event_time TEXT NOT NULL,
                        timestamp TEXT NOT NULL,
                        eye_closure_duration REAL NOT NULL,
                        ear REAL NOT NULL,
                        severity TEXT NOT NULL,
                        status TEXT NOT NULL
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE INDEX IF NOT EXISTS
                        idx_drowsiness_events_timestamp
                    ON drowsiness_events(timestamp DESC)
                    """
                )
                connection.commit()
            finally:
                connection.close()

    def save_drowsiness_event(
        self,
        *,
        episode_id,
        timestamp,
        eye_closure_duration,
        ear,
    ):
        duration = float(eye_closure_duration)
        ear_value = float(ear)
        if not math.isfinite(duration) or duration <= config.EYE_CLOSED_SECONDS:
            raise ValueError("Drowsiness event duration must exceed the eye-closure threshold.")
        if not math.isfinite(ear_value):
            raise ValueError("Drowsiness event EAR must be finite.")
        if not isinstance(timestamp, datetime):
            raise TypeError("Drowsiness event timestamp must be a datetime.")
        if timestamp.tzinfo is None:
            raise ValueError("Drowsiness event timestamp must include a timezone.")

        moment = timestamp.astimezone(timezone.utc)
        local_moment = moment.astimezone()
        episode_id = str(episode_id or uuid.uuid4())
        event_id = str(uuid.uuid4())
        description = (
            f"Eyes remained closed for {duration:.2f} seconds "
            f"(EAR {ear_value:.3f})."
        )
        severity = "high" if duration >= 5.0 else "moderate"
        record = {
            "event_id": event_id,
            "episode_id": episode_id,
            "event_type": "Drowsiness",
            "event_description": description,
            "event_date": local_moment.strftime("%Y-%m-%d"),
            "event_time": local_moment.strftime("%H:%M:%S"),
            "timestamp": moment.isoformat().replace("+00:00", "Z"),
            "eye_closure_duration": duration,
            "ear": ear_value,
            "severity": severity,
            "status": "confirmed",
        }

        with self._lock:
            connection = self._connect()
            try:
                cursor = connection.execute(
                    """
                    INSERT INTO drowsiness_events (
                        event_id, episode_id, event_type, event_description,
                        event_date, event_time, timestamp,
                        eye_closure_duration, ear, severity, status
                    ) VALUES (
                        :event_id, :episode_id, :event_type,
                        :event_description, :event_date, :event_time,
                        :timestamp, :eye_closure_duration, :ear, :severity,
                        :status
                    )
                    ON CONFLICT(episode_id) DO NOTHING
                    """,
                    record,
                )
                connection.commit()
                saved = connection.execute(
                    "SELECT * FROM drowsiness_events WHERE episode_id = ?",
                    (episode_id,),
                ).fetchone()
                if saved is None:
                    raise RuntimeError("Drowsiness event was not persisted.")
                return dict(saved), cursor.rowcount == 1
            finally:
                connection.close()

    def list_drowsiness_events(self, limit=3600):
        limit = max(1, min(int(limit), 3600))
        with self._lock:
            connection = self._connect()
            try:
                rows = connection.execute(
                    """
                    SELECT * FROM drowsiness_events
                    ORDER BY timestamp DESC, event_id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                return [dict(row) for row in rows]
            finally:
                connection.close()

    def count_drowsiness_events(self):
        with self._lock:
            connection = self._connect()
            try:
                row = connection.execute(
                    "SELECT COUNT(*) AS count FROM drowsiness_events"
                ).fetchone()
                return int(row["count"])
            finally:
                connection.close()
