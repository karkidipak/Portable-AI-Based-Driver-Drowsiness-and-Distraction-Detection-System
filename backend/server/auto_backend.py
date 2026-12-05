"""Start the FastAPI app in this process for the desktop monitor entry point."""

import json
import os
import threading
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


class BackendRuntime:
    def __init__(self, server=None, thread=None):
        self._server = server
        self._thread = thread

    def stop(self):
        if self._server is None or self._thread is None:
            return
        self._server.should_exit = True
        self._thread.join(timeout=8.0)
        if self._thread.is_alive():
            raise RuntimeError("FastAPI backend did not stop cleanly.")


def _read_health():
    try:
        with urlopen("http://127.0.0.1:8000/health", timeout=1.0) as response:
            if response.status != 200:
                raise RuntimeError(
                    f"Backend health check returned HTTP {response.status}."
                )
            return json.loads(response.read().decode("utf-8"))
    except URLError:
        return None


def _claim_existing_backend():
    request = Request(
        "http://127.0.0.1:8000/internal/monitoring/claim",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=5.0) as response:
            if response.status != 200:
                raise RuntimeError(
                    f"Could not hand camera to the monitor (HTTP {response.status})."
                )
    except URLError as exc:
        raise RuntimeError(
            "An API is already responding on port 8000 but cannot hand off "
            "camera ownership. Restart it with the project launcher."
        ) from exc


def start_backend():
    """Ensure port 8000 serves this API without competing for the camera."""
    existing = _read_health()
    if existing is not None:
        _claim_existing_backend()
        print(
            "[INFO] Reusing the FastAPI backend on port 8000; "
            "camera ownership is assigned to this monitor.",
            flush=True,
        )
        return BackendRuntime()

    os.environ["AUTONOMOUS_EXTERNAL_MONITOR"] = "1"
    import uvicorn

    from api_server import app

    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="0.0.0.0",
            port=8000,
            log_level="info",
        )
    )
    thread = threading.Thread(
        target=server.run,
        name="fastapi-backend",
        daemon=True,
    )
    thread.start()

    deadline = time.monotonic() + 25.0
    while time.monotonic() < deadline:
        if not thread.is_alive():
            raise RuntimeError("FastAPI backend exited before becoming ready.")
        if _read_health() is not None:
            print("[INFO] FastAPI backend ready on port 8000.", flush=True)
            return BackendRuntime(server, thread)
        time.sleep(0.25)

    server.should_exit = True
    thread.join(timeout=8.0)
    raise RuntimeError("FastAPI backend did not become ready within 25 seconds.")
