"""Central configuration for the AUTONOMOUS monitoring server.

Every tunable lives here so the capture, detection and streaming modules never
hard-code magic numbers. Values can be overridden with environment variables,
which is what makes the server usable on a laptop webcam, a DroidCam phone and
a Raspberry Pi without editing code.
"""

import os
import platform
from pathlib import Path


def _env_float(name, default):
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name, default):
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


PROJECT_ROOT = Path(__file__).resolve().parent.parent

def _project_path(environment_name, default):
    value = os.environ.get(environment_name, "").strip()
    if not value:
        return default
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


FACE_MODEL_PATH = _project_path(
    "AUTONOMOUS_MEDIAPIPE_MODEL",
    PROJECT_ROOT / "Function_Tests" / "face_landmarker.task",
)
FACE_LANDMARK_MODEL_PATH = _project_path(
    "AUTONOMOUS_FACE_LANDMARK_MODEL",
    PROJECT_ROOT / "models" / "face_landmark_model.dat",
)
FACE_DETECTOR_MODEL_PATH = _project_path(
    "AUTONOMOUS_FACE_DETECTOR_MODEL",
    PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx",
)
YOLO_ONNX_MODEL_PATH = _project_path(
    "AUTONOMOUS_PHONE_ONNX_MODEL",
    PROJECT_ROOT / "models" / "yolo11n.onnx",
)
YOLO_PT_MODEL_PATH = _project_path(
    "AUTONOMOUS_PHONE_PT_MODEL",
    PROJECT_ROOT / "yolo11n.pt",
)
SAMPLE_VIDEO_PATH = PROJECT_ROOT / "Function_Tests" / "test.mp4"
IS_RASPBERRY_PI_ARM64 = (
    platform.system() == "Linux"
    and platform.machine().lower() in {"aarch64", "arm64"}
)
FACE_BACKEND = os.environ.get("AUTONOMOUS_FACE_BACKEND", "auto").strip().lower()


def phone_model_path():
    """Choose the efficient ONNX runtime on Pi and preserve the Windows .pt path."""
    override = os.environ.get("AUTONOMOUS_PHONE_MODEL", "").strip()
    if override:
        path = Path(override).expanduser()
        return path if path.is_absolute() else PROJECT_ROOT / path
    if IS_RASPBERRY_PI_ARM64:
        return YOLO_ONNX_MODEL_PATH
    if YOLO_PT_MODEL_PATH.is_file():
        return YOLO_PT_MODEL_PATH
    return YOLO_ONNX_MODEL_PATH


HISTORY_DB_PATH = Path(
    os.environ.get(
        "AUTONOMOUS_HISTORY_DB",
        PROJECT_ROOT / "data" / "monitoring_history.sqlite3",
    )
)

FRAME_WIDTH = _env_int("AUTONOMOUS_FRAME_WIDTH", 640 if IS_RASPBERRY_PI_ARM64 else 960)
FRAME_HEIGHT = _env_int("AUTONOMOUS_FRAME_HEIGHT", 480 if IS_RASPBERRY_PI_ARM64 else 540)
TARGET_FPS = _env_int("AUTONOMOUS_TARGET_FPS", 10 if IS_RASPBERRY_PI_ARM64 else 24)
JPEG_QUALITY = 80
STREAM_INTERVAL_SECONDS = 1.0 / TARGET_FPS
PHONE_IMAGE_SIZE = _env_int(
    "AUTONOMOUS_PHONE_IMAGE_SIZE", 416 if IS_RASPBERRY_PI_ARM64 else 640
)
PHONE_ONNX_INPUT_SIZE = 416
OPENCV_THREADS = _env_int("AUTONOMOUS_OPENCV_THREADS", 1 if IS_RASPBERRY_PI_ARM64 else 0)
FACE_DETECTION_CONFIDENCE = _env_float("AUTONOMOUS_FACE_CONFIDENCE", 0.55)

# Detection thresholds (unchanged from the original engine).
EYE_THRESHOLD = 0.18
EYE_CLOSED_SECONDS = 1.0
MOUTH_THRESHOLD = 0.35
YAWN_SECONDS = 1.0
YAW_THRESHOLD = 20.0
PITCH_THRESHOLD = 15.0
DISTRACTION_SECONDS = 0.0
PHONE_CONFIDENCE = 0.35
PHONE_CLASS_ID = 67
PHONE_EVERY_N_FRAMES = _env_int("AUTONOMOUS_PHONE_EVERY_N_FRAMES", 4)

# A detected condition must persist this long before it is reported to clients.
EVENT_MIN_DURATION_SECONDS = 5.0
DROWSY_EVENT_DURATION = 5.0
EVENT_COOLDOWN_SECONDS = 10.0

# Colours are BGR because OpenCV draws in BGR.
GREEN = (70, 220, 100)
MESH_COLOR = (50, 225, 50)
WHITE = (245, 245, 245)
RED = (40, 40, 255)
AMBER = (30, 175, 250)
DARK = (18, 24, 28)
MUTED = (150, 165, 180)

# DroidCam exposes the phone camera as an MJPEG HTTP endpoint on port 4747.
DROIDCAM_PORT = 4747
DROIDCAM_VIDEO_PATH = "/video"
DEFAULT_DROIDCAM_HOST = "192.168.137.252"

# Local camera indexes are probed in this order when no explicit source is set.
WEBCAM_INDEXES = (0, 1, 2)
WEBCAM_BACKENDS = (
    ("CAP_ANY",)
    if IS_RASPBERRY_PI_ARM64
    else ("CAP_DSHOW", "CAP_MSMF", "CAP_ANY")
)
EXTERNAL_MONITOR_MODE = os.environ.get(
    "AUTONOMOUS_EXTERNAL_MONITOR", ""
).strip().lower() in {"1", "true", "yes", "on"}

# How long a source may stay silent before it is considered dead and reopened.
CAMERA_STALL_SECONDS = 3.0
RECONNECT_DELAY_SECONDS = 2.0
WARMUP_READ_ATTEMPTS = 15


def explicit_camera_source():
    """Return the operator-specified camera source, or None.

    Accepts a webcam index ("0"), a video file ("C:/clips/test.mp4"), an HTTP
    MJPEG endpoint ("http://192.168.137.2:4747/video") or a DroidCam host
    ("192.168.137.2") which is expanded into its MJPEG URL.
    """
    raw = os.environ.get("AUTONOMOUS_CAMERA", "").strip()
    if not raw:
        return None
    if raw.isdigit():
        return {"kind": "webcam", "index": int(raw)}
    lowered = raw.lower()
    if lowered.startswith("http://") or lowered.startswith("https://"):
        return {"kind": "http", "url": raw}
    if lowered.startswith("rtsp://"):
        return {"kind": "http", "url": raw}
    if Path(raw).is_file():
        return {"kind": "file", "path": raw}
    # A bare host resolves to the DroidCam endpoint.
    return {"kind": "http", "url": droidcam_url(raw)}


def droidcam_url(host):
    return f"http://{host}:{DROIDCAM_PORT}{DROIDCAM_VIDEO_PATH}"


def droidcam_candidates():
    """Ordered DroidCam endpoints to try automatically."""
    candidates = []
    configured = os.environ.get("DROIDCAM_URL", "").strip()
    if configured:
        candidates.append(configured)
    host = os.environ.get("DROIDCAM_HOST", "").strip()
    if host:
        candidates.append(droidcam_url(host))
    candidates.append(droidcam_url(DEFAULT_DROIDCAM_HOST))
    seen = set()
    unique = []
    for candidate in candidates:
        if candidate not in seen:
            seen.add(candidate)
            unique.append(candidate)
    return unique


MAX_FRAME_AGE_SECONDS = _env_float("AUTONOMOUS_MAX_FRAME_AGE", 5.0)
HEALTH_POLL_HINT_SECONDS = 2.0

# Optional Raspberry Pi hardware outputs.
# Enable with AUTONOMOUS_BUZZER_ENABLED=1 in the Pi environment.
BUZZER_PINS = (
    _env_int("AUTONOMOUS_BUZZER_1_PIN", 26),
    _env_int("AUTONOMOUS_BUZZER_2_PIN", 16),
    _env_int("AUTONOMOUS_BUZZER_3_PIN", 23),
)
RGB_LED_PINS = (
    _env_int("AUTONOMOUS_LED_RED_PIN", 17),
    _env_int("AUTONOMOUS_LED_GREEN_PIN", 27),
    _env_int("AUTONOMOUS_LED_BLUE_PIN", 22),
)
