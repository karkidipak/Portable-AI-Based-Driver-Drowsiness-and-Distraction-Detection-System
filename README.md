# Driver Drowsiness and Distraction Detection

This project is organized into two applications:

- `backend/` contains the FastAPI service, camera/AI pipeline, MediaPipe and YOLO models, tests, and persistent event history.
- `flutter_app/` contains the Flutter dashboard and Android application.

The original backend environment remains at the project root in `.venv`. The
backend also supports its own optional `backend/.venv`.

## Run the backend

From the project root in PowerShell, start the real camera monitor and FastAPI
server together:

```powershell
.\.venv\Scripts\python.exe backend\src\main.py --camera 0
```

Or, from the `backend` folder:

```powershell
..\.venv\Scripts\python.exe src\main.py --camera 0
```

This serves the existing REST and WebSocket API on port `8000`. Check
`http://127.0.0.1:8000/status`; confirmed drowsiness events remain in
`backend/data/monitoring_history.sqlite3`.

To create a new backend-local environment instead:

```powershell
Set-Location backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\main.py --camera 0
```

The `backend/start_autonomous.bat` launcher starts the FastAPI server on port
8000. `src/main.py` is the normal combined camera-monitor/backend entry point.

## Run the Flutter app

```powershell
Set-Location flutter_app
flutter pub get
flutter test
flutter run
```

On desktop, the Flutter app can find and start the sibling `backend/` folder.
Android cannot launch Python on the computer, so start the backend on the
computer first. The app retains automatic mDNS discovery and communicates with
the backend on port `8000`.

For Android wireless debugging, pair and connect the phone with the existing
Android SDK's `adb`, then select it with Flutter:

```powershell
adb pair <phone-ip>:<pairing-port>
adb connect <phone-ip>:<debugging-port>
flutter devices
flutter run -d <device-id>
```

Keep the phone and backend computer on the same network for automatic backend
discovery. `flutter_app/android/local.properties` retains this machine's
existing Android SDK configuration.

## Verification

Run the backend's focused tests from the project root:

```powershell
Set-Location backend
..\.venv\Scripts\python.exe -m unittest Function_Tests.test_detection_math Function_Tests.test_monitor_lock -v
```

The backend preserves the existing `/status`, `/history`,
`/emergency-contact`, `/internal/monitoring`, and `/ws/events` APIs.
For detection setup, camera troubleshooting, limitations, and alert details,
see [backend/README.md](backend/README.md).

This is a development prototype, not a certified safety device.
