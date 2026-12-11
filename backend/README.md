# Portable AI-Based Driver Drowsiness and Distraction Detection System

## Current prototype

This repository now includes a laptop/phone-camera software prototype. It is intended for development and demonstration only, not as a certified driver safety device.

### Detection features
- Facial landmarks using MediaPipe Face Mesh
- Eye Aspect Ratio (EAR) and sustained eye closure warning
- Mouth opening ratio and sustained yawning warning (heuristic)
- Approximate head pose using OpenCV solvePnP
- Optional cell-phone object detection using pretrained Ultralytics YOLO (COCO class `cell phone`)
- On-screen status, CSV event logging, screenshot capture
- Optional serial alert messages for later ESP32 integration

### Setup on Windows PowerShell

Use a supported Python version for the installed MediaPipe release. If installation fails, use Python 3.11 in a fresh virtual environment.

```powershell
Set-Location .\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Set-Location ..
```

For an actual face-image smoke test and the backend test suite:

```powershell
$env:AUTONOMOUS_FACE_TEST_IMAGE = "C:\path\to\licensed-face.jpg"
Push-Location .\backend
python -m unittest Function_Tests.test_rpi_compat -v
python -m unittest discover -s Function_Tests -p "test_*.py" -v
Pop-Location
```

The Windows backend continues using MediaPipe FaceLandmarker and the existing
YOLO `.pt` model. Model paths can be overridden with the `AUTONOMOUS_*_MODEL`
environment variables; relative values resolve from the backend project
directory.

### Raspberry Pi 4

The ARM64 backend uses OpenCV YuNet plus its 68-point FacemarkKazemi model and
OpenCV DNN for the included YOLO11n ONNX phone model. It does not import
MediaPipe on Linux ARM64. See the [Raspberry Pi installation guide](RASPBERRY_PI_INSTALL.md)
for Debian/Raspberry Pi OS requirements, exact commands, model licenses, and
test instructions.

### FastAPI dashboard backend

Start the desktop monitor and its FastAPI backend together with:

```powershell
python src/main.py --camera 0
```

This starts FastAPI on port `8000` automatically, assigns the camera to the
desktop monitor, and sends real timestamped samples to the API. If an API is
already running on port `8000`, the monitor asks it to release its camera
before opening its own stream. The API remains available at `/status`,
`/history`, and `/ws/events`; webcam frames are never sent to dashboard clients.

To run the backend's built-in camera pipeline without the separate desktop
monitor, run `python api_server.py` instead. Do not start both camera pipelines
independently; the internal handoff is performed automatically when launching
`src/main.py`.

The capture pipeline rejects webcams that open but only return blank/black
frames, preserves the camera's native image aspect ratio for face analysis, and
processes each captured frame only once. If the camera appears offline, check
Windows camera privacy permissions, the physical privacy shutter, and the
selected device/index. The terminal prints per-frame dimensions, face count,
landmark availability, and measured left/right/average EAR. MediaPipe's
FaceLandmarker Tasks result does not expose a face-confidence score, so it is
reported as unavailable rather than estimated.

Run the combined monitor and backend from the project directory:

```powershell
python src/main.py --camera 0
```

The desktop monitor sends a fresh sample every 0.5 seconds by default. Use
`--no-backend-sync` to run it without publishing, or `--backend-url` to select
another local ingestion URL.
YOLO phone detections are included in those samples; the backend emits one
WebSocket dashboard alert on each transition into a phone-detected episode.

Confirmed eye-closure events (EAR below `0.18` continuously for more than
2 seconds) are saved to `data/monitoring_history.sqlite3`. The `/history`
response preserves its rolling graph samples in `data` and returns persistent
event records in `events`. Drowsiness counts are read from the SQLite record
count and remain stable across backend restarts.

### Run
```powershell
python src/main.py --camera 0
```
Try another camera index if required:
```powershell
python src/main.py --camera 1
```
If the phone is exposed as a network stream, pass its stream URL:
```powershell
python src/main.py --camera "http://PHONE_STREAM_URL"
```
The backend's included `models/yolo11n.onnx` and root `yolo11n.pt` are used
locally without downloading weights at startup. Phone detection can miss phones;
it detects a phone object, not whether the driver is using it.

### Controls
- `q`: quit
- `s`: save screenshot to `logs/`

### Optional ESP32 serial integration
Once ESP32 firmware is ready and the correct port is known:
```powershell
python src/main.py --camera 0 --serial-port COM5
```
Replace `COM5` with the actual device port. The Python app sends newline-terminated messages like `ALERT,DROWSINESS|YAWNING`. Agree on and implement the same protocol in the ESP32 firmware before connecting a real buzzer or LED. Serial integration is optional and is not physically tested without the board.

### Test the mathematical helpers
```powershell
python -m unittest Function_Tests.test_detection_math Function_Tests.test_monitor_lock -v
```

### Important limitations
- EAR/MAR and head-pose thresholds need calibration for camera placement, face shape, lighting, and individual users.
- Yawning uses a simple mouth-opening heuristic and may produce false positives.
- Head direction is approximate and should be calibrated against neutral posture.
- COCO phone detection detects a phone in the image; it does not confirm phone use by the driver.
- No hardware is physically integrated or validated yet.
- This prototype is not suitable for real driving or safety-critical use.
