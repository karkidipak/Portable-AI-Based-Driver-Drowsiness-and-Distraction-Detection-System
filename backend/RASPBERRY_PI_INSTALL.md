# Raspberry Pi 4 installation

This backend supports the Raspberry Pi 4 Model B on 64-bit Linux. On ARM64 it
selects OpenCV YuNet plus OpenCV FacemarkKazemi and never imports MediaPipe.
Phone detection uses the included YOLO11n ONNX model through OpenCV DNN.

## Camera OS prerequisite

Picamera2 is supported and installed by Raspberry Pi OS, not by Debian 13's
standard package archive. For a CSI camera, use the 64-bit Raspberry Pi OS
Trixie image and install Picamera2 from its OS repository. A plain Debian 13
installation can use a USB/V4L2 webcam; the application also retains the
Picamera2 source for supported Raspberry Pi OS installations.

On Raspberry Pi OS Trixie:

```bash
sudo apt update
sudo apt full-upgrade -y
sudo apt install -y python3.13 python3.13-venv python3-picamera2
python3.13 --version
```

The reported Python version should be 3.13.x. Then create the application
environment from the backend directory:

```bash
cd ~/Portable-AI-Based-Driver-Drowsiness-and-Distraction-Detection-System/backend
python3.13 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-rpi.txt
```

`--system-site-packages` makes the OS-provided Picamera2/libcamera bindings
visible inside the virtual environment. The Pi requirements intentionally do
not install MediaPipe, PyTorch, or Ultralytics.

## Included model assets

The required face detector, face-landmark, and phone ONNX files are included in
`models/`. Their sources, licenses, and checksums are listed in
[`models/README.md`](models/README.md). If a file is missing, follow its
verified recovery command there before running tests.

Check the installed runtime and all three models:

```bash
python -c "import cv2; from cv2 import face; from picamera2 import Picamera2; print('OpenCV', cv2.__version__, 'Kazemi', hasattr(face, 'createFacemarkKazemi'), 'Picamera2 ready')"
python -m unittest Function_Tests.test_rpi_compat -v
```

To run tests that exercise face landmarks on a real image, supply a local
portrait for which you have permission to use:

```bash
export AUTONOMOUS_FACE_TEST_IMAGE="$HOME/Pictures/face-test.jpg"
python -m unittest Function_Tests.test_rpi_compat -v
```

Without that environment variable, only the image-dependent assertions are
skipped; the tests still load both face models, run the phone ONNX model, check
the ARM64 backend selection, and validate the API contract.

Run the existing backend test suite:

```bash
python -m unittest discover -s Function_Tests -p 'test_*.py' -v
```

## Start the API

```bash
python api_server.py
```

The default Pi camera mode is 640x480 at 10 FPS. The phone model runs on CPU with a fixed 416x416 ONNX input every four
processed frames. OpenCV is limited to one thread to avoid oversubscribing the
2GB system. Camera and scheduling defaults can be adjusted with
`AUTONOMOUS_FRAME_WIDTH`, `AUTONOMOUS_FRAME_HEIGHT`,
`AUTONOMOUS_TARGET_FPS`, `AUTONOMOUS_PHONE_EVERY_N_FRAMES`, and
`AUTONOMOUS_OPENCV_THREADS`. `AUTONOMOUS_PHONE_IMAGE_SIZE` applies to the
Windows PyTorch model; the included static-shape ONNX model uses 416x416.

The server prints the active face and phone detector during startup. The
Flutter-facing endpoints and `/ws/events` payload format are unchanged.

For a USB webcam, set the source explicitly if required:

```bash
AUTONOMOUS_CAMERA=0 python api_server.py
```

## Limitations

- The face models and ONNX model were loaded and run on this development host;
  actual Raspberry Pi 4 camera, thermal, memory, and sustained-FPS behavior
  still needs a hardware validation run.
- Plain Debian 13 does not provide `python3-picamera2` in its standard package
  archive. Use Raspberry Pi OS Trixie for supported CSI camera installation,
  or use a USB webcam on plain Debian.
- The landmark model returns 68 2D points. Head pose is an approximate
  six-point solvePnP estimate and, like the existing MediaPipe path, requires
  a brief neutral-posture calibration.
- This prototype is not a certified safety device. Alert thresholds must be
  calibrated for the camera, mounting position, lighting, and driver.
