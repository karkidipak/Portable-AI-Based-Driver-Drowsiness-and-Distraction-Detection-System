import unittest
import asyncio
import json
import threading
import tempfile
from unittest.mock import patch
from datetime import datetime, timezone
from pathlib import Path
from src.main import aspect_ratio, distance
from server.camera import has_visual_signal
from server.geometry import LEFT_EYE_CORNERS, LEFT_EYE_LIDS, RIGHT_EYE_CORNERS, RIGHT_EYE_LIDS, eye_ratios
import numpy as np
import api_server
from server import events
from server.history_store import EventStore
from starlette.requests import Request

class DetectionMathTests(unittest.TestCase):
    def test_distance_same_point(self):
        self.assertEqual(distance((2, 3), (2, 3)), 0.0)

    def test_eye_ratio_open_shape_positive(self):
        points = [(0, 2), (2, 0), (4, 0), (6, 2), (4, 4), (2, 4)]
        ratio = aspect_ratio(points)
        self.assertGreater(ratio, 0.0)

    def test_eye_ratio_zero_width(self):
        points = [(1, 1)] * 6
        self.assertEqual(aspect_ratio(points), 0.0)

    def test_eye_ratios_return_independent_measurements(self):
        points = [(0.0, 0.0)] * 468
        for corners, lids in (
            (LEFT_EYE_CORNERS, LEFT_EYE_LIDS),
            (RIGHT_EYE_CORNERS, RIGHT_EYE_LIDS),
        ):
            points[corners[0]] = (0.0, 0.0)
            points[corners[1]] = (10.0, 0.0)
            points[lids[0][0]] = (2.0, 2.0)
            points[lids[0][1]] = (2.0, 0.0)
            points[lids[1][0]] = (8.0, 2.0)
            points[lids[1][1]] = (8.0, 0.0)
        self.assertEqual(eye_ratios(points), (0.2, 0.2))

    def test_camera_blank_frame_is_rejected_but_dim_textured_frame_is_usable(self):
        black = np.zeros((32, 32, 3), dtype=np.uint8)
        dim = np.tile(np.array([[0, 2], [3, 5]], dtype=np.uint8), (16, 16))
        dim = np.repeat(dim[:, :, None], 3, axis=2)
        self.assertFalse(has_visual_signal(black))
        self.assertTrue(has_visual_signal(dim))


class MonitoringSynchronizationTests(unittest.TestCase):
    def setUp(self):
        self.previous_store = events._event_store
        self.previous_state = dict(events._monitoring_state)
        self.previous_history = list(events._history)
        self.previous_external_seen = events._external_source_last_seen
        self.previous_latest_event = events.get_latest_event()
        self.notifications_patch = patch(
            "server.events.notifications.handle_detection_event"
        )
        self.notifications_patch.start()
        self.temporary_directory = tempfile.TemporaryDirectory()
        events.configure_event_store(
            EventStore(Path(self.temporary_directory.name) / "history.sqlite3")
        )
        events._monitoring_state.update({
            "face_detected": False,
            "eye_landmarks_available": False,
            "eye_signal": None,
            "eye_closure_duration": 0.0,
            "drowsiness_detected": False,
            "drowsiness_count": 0,
            "eye_closure_episode_id": None,
            "distraction_detected": False,
            "distraction_count": 0,
            "phone_detected": False,
            "phone_confidence": None,
            "phone_box": None,
        })
        events._history.clear()
        events._external_source_last_seen = 0.0

    def tearDown(self):
        events.configure_event_store(self.previous_store)
        events._monitoring_state.clear()
        events._monitoring_state.update(self.previous_state)
        events._history.clear()
        events._history.extend(self.previous_history)
        events._external_source_last_seen = self.previous_external_seen
        events._latest_event = self.previous_latest_event
        self.notifications_patch.stop()
        self.temporary_directory.cleanup()

    def test_external_detector_sample_reaches_status_and_websocket(self):
        received = []
        delivered = threading.Event()
        confirmed_delivered = threading.Event()
        loop = asyncio.new_event_loop()
        loop_thread = threading.Thread(target=loop.run_forever)

        class FakeWebSocket:
            async def send_text(self, message):
                payload = json.loads(message)
                received.append(payload)
                delivered.set()
                if payload.get("type") == "detection_confirmed":
                    confirmed_delivered.set()

        client = FakeWebSocket()
        previous_loop = events._loop
        loop_thread.start()
        events.bind_loop(loop)
        events.register(client)
        try:
            request = Request({
                "type": "http",
                "method": "POST",
                "path": "/internal/monitoring",
                "headers": [],
                "client": ("127.0.0.1", 54321),
                "server": ("127.0.0.1", 8000),
                "scheme": "http",
                "query_string": b"",
            })
            sample = api_server.MonitoringSample(
                timestamp=datetime.now(timezone.utc),
                face_detected=True,
                eye_landmarks_available=True,
                left_ear=0.24,
                right_ear=0.26,
                eye_signal=0.25,
                ear=0.25,
                eye_closure_duration=0.0,
                drowsiness_detected=False,
                distraction_detected=False,
                head_pose={"yaw": 1.2, "pitch": -0.5},
            )
            result = api_server.ingest_monitoring(sample, request)
            self.assertTrue(delivered.wait(2.0))

            status = api_server.status_payload()
            self.assertTrue(result["accepted"])
            self.assertTrue(status["face_detected"])
            self.assertTrue(status["eye_landmarks_available"])
            self.assertEqual(status["camera"], "online")
            self.assertEqual(status["ear"], 0.25)
            self.assertEqual(status["left_ear"], 0.24)
            self.assertEqual(status["right_ear"], 0.26)
            self.assertEqual(received[-1]["face_detected"], status["face_detected"])
            self.assertEqual(received[-1]["ear"], status["ear"])
            history = api_server.history(limit=120)["data"]
            self.assertTrue(any(item.get("ear") == 0.25 for item in history))
            self.assertEqual(api_server.history(limit=120)["events"], [])

            count = status["drowsiness_count"]
            drowsy_sample = {
                "type": "eye_signal",
                "face_detected": True,
                "eye_landmarks_available": True,
                "left_ear": 0.15,
                "right_ear": 0.16,
                "eye_signal": 0.155,
                "ear": 0.155,
                "eye_closure_duration": 2.1,
                "drowsiness_detected": True,
                "distraction_detected": False,
                "camera_active": True,
            }
            events.broadcast(drowsy_sample, source="external")
            events.broadcast(drowsy_sample, source="external")
            self.assertTrue(confirmed_delivered.wait(2.0))
            self.assertEqual(
                api_server.status_payload()["drowsiness_count"], count + 1
            )
            events.broadcast({
                "type": "monitoring_update",
                "face_detected": False,
                "eye_landmarks_available": False,
                "eye_signal": None,
                "ear": None,
                "drowsiness_detected": False,
                "distraction_detected": False,
                "camera_active": False,
            })
            self.assertTrue(api_server.status_payload()["face_detected"])
            self.assertEqual(api_server.status_payload()["drowsiness_count"], count + 1)
            self.assertEqual(len(api_server.history(limit=120)["events"]), 1)
            self.assertTrue(any(
                item.get("type") == "detection_confirmed" and item.get("event_id")
                for item in received
            ))
        finally:
            events.unregister(client)
            events.bind_loop(previous_loop)
            loop.call_soon_threadsafe(loop.stop)
            loop_thread.join(timeout=2.0)
            loop.close()

    def test_persistent_drowsiness_requires_more_than_two_seconds_once_per_episode(self):
        def publish(duration, closed, episode_id=None, landmarks=True):
            events.broadcast({
                "type": "eye_signal",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "face_detected": True,
                "eye_landmarks_available": landmarks,
                "eye_signal": 0.15 if closed else 0.25,
                "ear": 0.15 if closed else 0.25,
                "eye_closure_duration": duration,
                "eye_closure_episode_id": episode_id,
                "drowsiness_detected": closed,
                "distraction_detected": False,
            }, source="external")

        publish(1.0, True, "episode-1")
        publish(2.0, True, "episode-1")
        self.assertEqual(api_server.status_payload()["drowsiness_count"], 0)

        publish(2.01, True, "episode-1")
        publish(5.0, True, "episode-1")
        self.assertEqual(api_server.status_payload()["drowsiness_count"], 1)
        self.assertEqual(len(api_server.history(limit=120)["events"]), 1)

        publish(0.0, False)
        publish(2.1, True, "episode-2")
        self.assertEqual(api_server.status_payload()["drowsiness_count"], 2)
        self.assertEqual(len(api_server.history(limit=120)["events"]), 2)

        reopened_store = EventStore(events._event_store.path)
        self.assertEqual(reopened_store.count_drowsiness_events(), 2)
        self.assertEqual(
            api_server.status_payload()["drowsiness_count"],
            reopened_store.count_drowsiness_events(),
        )
        self.assertEqual(
            api_server.history(limit=120)["events"][0]["event"],
            "Drowsiness",
        )

    def test_missing_eye_landmarks_do_not_create_drowsiness_history(self):
        events.broadcast({
            "type": "monitoring_update",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "face_detected": False,
            "eye_landmarks_available": False,
            "eye_signal": None,
            "eye_closure_duration": 9.0,
            "drowsiness_detected": True,
        }, source="external")
        self.assertEqual(api_server.status_payload()["drowsiness_count"], 0)
        self.assertEqual(api_server.history(limit=120)["events"], [])

    def test_phone_detection_emits_one_websocket_alert_per_detection_episode(self):
        received = []
        condition = threading.Condition()
        loop = asyncio.new_event_loop()
        loop_thread = threading.Thread(target=loop.run_forever)

        class FakeWebSocket:
            async def send_text(self, message):
                with condition:
                    received.append(json.loads(message))
                    condition.notify_all()

        client = FakeWebSocket()
        previous_loop = events._loop
        loop_thread.start()
        events.bind_loop(loop)
        events.register(client)

        def publish(phone_detected):
            timestamp = datetime.now(timezone.utc)
            sample = api_server.MonitoringSample(
                timestamp=timestamp,
                face_detected=True,
                eye_landmarks_available=False,
                phone_detected=phone_detected,
                phone_confidence=0.87 if phone_detected else None,
                phone_box=(10, 20, 50, 80) if phone_detected else None,
            )
            request = Request({
                "type": "http",
                "method": "POST",
                "path": "/internal/monitoring",
                "headers": [],
                "client": ("127.0.0.1", 54321),
                "server": ("127.0.0.1", 8000),
                "scheme": "http",
                "query_string": b"",
            })
            return api_server.ingest_monitoring(sample, request)

        def wait_for_alert_count(count):
            with condition:
                self.assertTrue(condition.wait_for(
                    lambda: sum(
                        item.get("event") == "Phone detected"
                        for item in received
                    ) >= count,
                    timeout=2.0,
                ))

        try:
            response = publish(True)
            self.assertTrue(response["accepted"])
            wait_for_alert_count(1)
            self.assertTrue(api_server.status_payload()["phone_detected"])
            self.assertEqual(api_server.status_payload()["phone_confidence"], 0.87)
            publish(True)
            alerts = [
                item for item in events.get_history()
                if item.get("event") == "Phone detected"
            ]
            self.assertEqual(len(alerts), 1)

            publish(False)
            publish(True)
            wait_for_alert_count(2)
            alerts = [
                item for item in events.get_history()
                if item.get("event") == "Phone detected"
            ]
            self.assertEqual(len(alerts), 2)
            self.assertTrue(all(
                item["type"] == "detection_alert"
                for item in received
                if item.get("event") == "Phone detected"
            ))
        finally:
            events.unregister(client)
            events.bind_loop(previous_loop)
            loop.call_soon_threadsafe(loop.stop)
            loop_thread.join(timeout=2.0)
            loop.close()


if __name__ == "__main__":
    unittest.main()
