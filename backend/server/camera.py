"""Camera sources for the AUTONOMOUS server.

A source is anything that can hand back frames: a local webcam, the DroidCam
phone camera exposed over HTTP, or a video file used for demos and tests.

The important behaviour here is honesty about failure. A device can open and
still never deliver a frame (that is what a disconnected DroidCam virtual camera
does), so every source is validated by actually reading a frame before it is
accepted.
"""

import time
import urllib.error
import urllib.request

import cv2
import numpy as np

from . import config


class CameraSource:
    """Base interface for anything that produces BGR frames."""

    label = "camera"
    detail = ""

    def read(self):
        """Return (ok, frame). Must never raise for recoverable conditions."""
        raise NotImplementedError

    def release(self):
        raise NotImplementedError

class Picamera2Source(CameraSource):
    def __init__(self):
        self.label = "Raspberry Pi Camera"
        self._camera = None

    def open(self):
        try:
            from picamera2 import Picamera2

            camera = Picamera2()
            camera.configure(
                camera.create_video_configuration(
                    main={"size": (640, 480), "format": "BGR888"}
                )
            )
            camera.start()
            time.sleep(2)

            frame = camera.capture_array()
            if frame is None or frame.size == 0 or not has_visual_signal(frame):
                camera.stop()
                self.detail = "No usable camera image"
                return False

            self._camera = camera
            self.detail = "streaming"
            print("[INFO] Raspberry Pi Camera connected", flush=True)
            return True

        except Exception as exc:
            self.detail = str(exc)
            print(f"[WARN] Pi camera failed: {exc}", flush=True)
            return False

    def read(self):
        if self._camera is None:
            return False, None
        try:
            frame = self._camera.capture_array()
            if frame is None or frame.size == 0:
                return False, None
            return True, frame
        except Exception:
            return False, None

    def release(self):
        if self._camera is not None:
            self._camera.stop()
            self._camera = None
class WebcamSource(CameraSource):

    def __init__(self, index, backend_name):
        self.index = index
        self.backend_name = backend_name
        self.label = f"webcam {index} ({backend_name})"

        self._cap = None

    def open(self):
        backend = getattr(cv2, self.backend_name, cv2.CAP_ANY)
        cap = cv2.VideoCapture(self.index, backend)
        if not cap.isOpened():
            cap.release()
            return False

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        last_frame = None
        for _ in range(config.WARMUP_READ_ATTEMPTS):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                last_frame = frame
            if ok and frame is not None and frame.size > 0 and has_visual_signal(frame):
                self._cap = cap
                self.detail = "streaming"
                return True
            time.sleep(0.08)

        cap.release()
        if last_frame is not None:
            mean, deviation = _frame_luminance_stats(last_frame)
            self.detail = (
                "camera returned black/near-black frames "
                f"(gray mean={mean:.1f}, deviation={deviation:.1f})"
            )
        else:
            self.detail = "camera opened but did not deliver frames"
        print(
            f"[WARN] {self.label} produced no usable frames: {self.detail}. "
            "Check camera privacy permissions, shutter, and selected device.",
            flush=True,
        )
        return False

    def read(self):
        if self._cap is None:
            return False, None
        ok, frame = self._cap.read()
        if not ok or frame is None or frame.size == 0 or not has_visual_signal(frame):
            return False, None
        return True, frame

    def release(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class Picamera2Source(CameraSource):
    """Raspberry Pi CSI camera capture through the supported Picamera2 API."""

    label = "Picamera2"

    def __init__(self):
        self._camera = None

    def open(self):
        try:
            from picamera2 import Picamera2
        except ImportError:
            self.detail = "Picamera2 is not installed"
            print("[WARN] Picamera2 is unavailable; trying other camera sources.", flush=True)
            return False

        try:
            self._camera = Picamera2()
            camera_config = self._camera.create_video_configuration(
                main={
                    "size": (config.FRAME_WIDTH, config.FRAME_HEIGHT),
                    "format": "RGB888",
                },
                buffer_count=2,
                queue=False,
                controls={"FrameRate": config.TARGET_FPS},
            )
            self._camera.configure(camera_config)
            self._camera.start()
            time.sleep(0.5)
            for _ in range(config.WARMUP_READ_ATTEMPTS):
                ok, frame = self.read()
                if ok:
                    self.detail = "streaming"
                    return True
                time.sleep(0.08)
        except (OSError, RuntimeError) as exc:
            self.detail = "Picamera2 could not start: " + str(exc)
            print("[WARN] " + self.detail + "; trying other camera sources.", flush=True)
            self.release()
            return False

        self.detail = "Picamera2 started but produced no usable frames"
        self.release()
        return False

    def read(self):
        if self._camera is None:
            return False, None
        try:
            frame = self._camera.capture_array("main")
        except (OSError, RuntimeError):
            return False, None
        if frame is None or frame.size == 0:
            return False, None
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        if not has_visual_signal(frame):
            return False, None
        return True, frame

    def release(self):
        if self._camera is not None:
            camera = self._camera
            self._camera = None
            try:
                camera.stop()
            except (OSError, RuntimeError) as exc:
                print("[WARN] Picamera2 stop failed: " + str(exc), flush=True)
            try:
                camera.close()
            except (OSError, RuntimeError) as exc:
                print("[WARN] Picamera2 close failed: " + str(exc), flush=True)


def has_visual_signal(frame):
    """Reject black/noise-only frames while accepting dim but visible scenes."""
    mean, deviation = _frame_luminance_stats(frame)
    return mean >= 2.5 or deviation >= 4.0


def _frame_luminance_stats(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean, deviation = cv2.meanStdDev(gray)
    return float(mean[0, 0]), float(deviation[0, 0])


class HttpMjpegSource(CameraSource):
    """Reads a multipart MJPEG stream such as DroidCam's /video endpoint."""

    def __init__(self, url, timeout=6.0):
        self.url = url
        self.timeout = timeout
        self.label = url
        self._response = None
        self._buffer = bytearray()

    def open(self):
        try:
            request = urllib.request.Request(
                self.url,
                headers={"User-Agent": "AUTONOMOUS-monitor/1.0"},
            )
            response = urllib.request.urlopen(request, timeout=self.timeout)
        except (urllib.error.URLError, OSError, ValueError):
            self.detail = "endpoint unreachable"
            return False

        self._response = response
        self._buffer = bytearray()
        ok, _ = self.read()
        if not ok:
            self.release()
            self.detail = "endpoint returned no usable (non-black) frame"
            return False

        self.detail = "streaming"
        return True

    def read(self):
        if self._response is None:
            return False, None

        deadline = time.perf_counter() + self.timeout
        while time.perf_counter() < deadline:
            frame = self._pop_frame()
            if frame is not None:
                if has_visual_signal(frame):
                    return True, frame
                continue
            try:
                chunk = self._response.read(8192)
            except (OSError, ValueError):
                return False, None
            if not chunk:
                return False, None
            self._buffer.extend(chunk)

        return False, None

    def _pop_frame(self):
        start = self._buffer.find(b"\xff\xd8")
        if start == -1:
            if len(self._buffer) > 4:
                del self._buffer[:-4]
            return None

        end = self._buffer.find(b"\xff\xd9", start + 2)
        if end == -1:
            if start > 0:
                del self._buffer[:start]
            return None

        jpeg = bytes(self._buffer[start:end + 2])
        del self._buffer[:end + 2]
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            return None
        return frame

    def release(self):
        if self._response is not None:
            try:
                self._response.close()
            except Exception:
                pass
            self._response = None
        self._buffer = bytearray()


class VideoFileSource(CameraSource):
    """Loops a video file so the dashboard can be demonstrated without hardware."""

    def __init__(self, path):
        self.path = str(path)
        self.label = f"file {path}"
        self._cap = None

    def open(self):
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            cap.release()
            self.detail = "video file could not be opened"
            return False
        self._cap = cap
        self.detail = "looping file"
        return True

    def read(self):
        if self._cap is None:
            return False, None
        ok, frame = self._cap.read()
        if not ok or frame is None or frame.size == 0:
            # Loop back to the first frame instead of going dark.
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
            if not ok or frame is None or frame.size == 0:
                return False, None
        return True, frame

    def release(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def _candidate_sources():
    """Build the ordered list of sources to try, best first."""
    explicit = config.explicit_camera_source()
    if explicit is not None:
        kind = explicit.get("kind")
        if kind == "webcam":
            index = explicit["index"]
            for backend_name in config.WEBCAM_BACKENDS:
                yield WebcamSource(index, backend_name)
        elif kind == "http":
            yield HttpMjpegSource(explicit["url"])
        elif kind == "file":
            yield VideoFileSource(explicit["path"])
        return
    if config.IS_RASPBERRY_PI_ARM64:
        yield Picamera2Source()

    for index in config.WEBCAM_INDEXES:
        for backend_name in config.WEBCAM_BACKENDS:
            yield WebcamSource(index, backend_name)

    for url in config.droidcam_candidates():
        yield HttpMjpegSource(url)

    if config.SAMPLE_VIDEO_PATH.is_file():
        yield VideoFileSource(config.SAMPLE_VIDEO_PATH)


def open_first_available(on_attempt=None):
    """Return the first source that truly delivers a frame, or None."""
    for source in _candidate_sources():
        if on_attempt is not None:
            on_attempt(source.label)
        if source.open():
            return source
        source.release()
    return None
