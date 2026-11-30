"""AUTONOMOUS driver monitoring API.

Run with:
    uvicorn api_server:app --host 0.0.0.0 --port 8000

Endpoints
    GET  /            service banner
    GET  /health      camera + engine state, polled by the Flutter dashboard
    GET  /status      detailed diagnostics
    GET  /snapshot    single JPEG of the current frame
    GET  /video       MJPEG stream consumed by the dashboard camera panel
    WS   /ws/events   warning events pushed to the dashboard
"""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse

from server import config, events, placeholder
from server.frame_hub import hub
from server.stream import mjpeg_stream
from server.worker import AnalysisWorker, CaptureWorker

capture_worker = CaptureWorker()
analysis_worker = AnalysisWorker(capture_worker, on_event=events.broadcast)

STREAM_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


@asynccontextmanager
async def lifespan(_app):
    events.bind_loop(asyncio.get_running_loop())

    print("[INFO] Starting capture pipeline...", flush=True)
    capture_worker.start()
    analysis_worker.start()
    print("[INFO] Pipeline running.", flush=True)

    try:
        yield
    finally:
        capture_worker.stop()
        analysis_worker.stop()
        print("[INFO] Pipeline stopped.", flush=True)


app = FastAPI(title="AUTONOMOUS Driver Monitoring API", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _status_payload():
    snapshot = hub.describe()
    return {
        "status": "ok" if snapshot["camera_online"] else "degraded",
        "connection": "active",
        "camera": "online" if snapshot["camera_online"] else "offline",
        "ai_engine": "ready" if analysis_worker.ready else "not_ready",
        "source": snapshot["source"],
        "detail": snapshot["detail"],
        "fps": snapshot["fps"],
        "frame_age_seconds": snapshot["frame_age_seconds"],
        "websocket_clients": events.connection_count(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/")
def home():
    return {
        "status": "connected",
        "device": "AUTONOMOUS",
        "message": "Python FastAPI server is running with the AI engine",
        "endpoints": ["/health", "/status", "/snapshot.jpg", "/video", "/ws/events"],
    }


@app.get("/health")
def health():
    # Always 200: the dashboard uses the body to decide what to display, and a
    # 503 would make it treat an offline camera as an unreachable server.
    return JSONResponse(_status_payload())


@app.get("/status")
def status():
    return JSONResponse(_status_payload())


@app.get("/snapshot.jpg")
def snapshot():
    jpeg, _version, _published_at = hub.snapshot()
    if jpeg is None:
        jpeg = placeholder.status_jpeg(hub.describe()["detail"])
    if jpeg is None:
        return Response(status_code=503)
    return Response(content=jpeg, media_type="image/jpeg", headers=STREAM_HEADERS)


@app.get("/video")
def video_feed():
    return StreamingResponse(
        mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers=STREAM_HEADERS,
    )


@app.websocket("/ws/events")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    events.register(websocket)
    print("[INFO] Dashboard WebSocket connected.", flush=True)

    try:
        while True:
            await asyncio.sleep(20)
            await websocket.send_json({"type": "ping"})
    except (WebSocketDisconnect, ConnectionResetError):
        print("[INFO] Dashboard WebSocket disconnected.", flush=True)
    except Exception as error:
        print("[WARN] WebSocket error: " + repr(error), flush=True)
    finally:
        events.unregister(websocket)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
