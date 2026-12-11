"""AUTONOMOUS driver safety API. Camera frames are processed locally and optionally previewed over the local network."""
import asyncio
import ipaddress
import math
from contextlib import asynccontextmanager
from datetime import datetime,timezone
from typing import Optional
from dotenv import load_dotenv
load_dotenv()  # Read private Twilio credentials from the project .env file.
from fastapi import FastAPI,WebSocket,WebSocketDisconnect,HTTPException,Query,Request
from fastapi.responses import StreamingResponse
import cv2
import time

from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel,Field
from server import events,notifications,discovery,config
from server.worker import AnalysisWorker,CaptureWorker,get_runtime_state
capture_worker=CaptureWorker(); analysis_worker=AnalysisWorker(capture_worker,on_event=events.broadcast)
_external_monitor_claimed=config.EXTERNAL_MONITOR_MODE
_CORS_ORIGIN_REGEX=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"
class ContactRequest(BaseModel):
    phone_number:str=Field(...,description='International format, e.g. +821043842205')
    enabled:bool=True
class MonitoringSample(BaseModel):
    timestamp:datetime
    face_detected:bool
    eye_landmarks_available:bool
    left_ear:Optional[float]=None
    right_ear:Optional[float]=None
    eye_signal:Optional[float]=None
    ear:Optional[float]=None
    eye_closure_duration:float=Field(default=0.0,ge=0.0)
    drowsiness_detected:bool=False
    distraction_detected:bool=False
    face_box:Optional[tuple[int,int,int,int]]=None
    head_pose:Optional[dict[str,float]]=None
    detection_status:Optional[str]=None
    eye_closure_episode_id:Optional[str]=None
    phone_detected:bool=False
    phone_confidence:Optional[float]=Field(default=None,ge=0.0,le=1.0)
    phone_box:Optional[tuple[int,int,int,int]]=None

def _require_loopback(request:Request):
    client=request.client
    try:
        is_loopback=client is not None and ipaddress.ip_address(client.host).is_loopback
    except ValueError:
        is_loopback=False
    if not is_loopback:
        raise HTTPException(status_code=403,detail='This internal endpoint is restricted to this computer.')

async def refresh_discovery():
    loop=asyncio.get_running_loop()
    while True:
        await asyncio.sleep(15)
        try:
            await loop.run_in_executor(None,discovery.register)
        except Exception as exc:
            print(f'[WARN] mDNS refresh could not complete: {exc}',flush=True)

@asynccontextmanager
async def lifespan(app):
    events.bind_loop(asyncio.get_running_loop())
    loop=asyncio.get_running_loop()
    try:
        await loop.run_in_executor(None, discovery.register)
    except Exception as exc:
        print(f'[WARN] mDNS startup could not complete: {exc}',flush=True)
    discovery_task=asyncio.create_task(refresh_discovery())
    if config.EXTERNAL_MONITOR_MODE:
        print('[INFO] External monitor mode: backend will not open a camera.',flush=True)
    else:
        print('[INFO] Starting private camera-to-AI pipeline...',flush=True)
        capture_worker.start()
        analysis_worker.start()
    try: yield
    finally:
        discovery_task.cancel()
        try:
            await discovery_task
        except asyncio.CancelledError:
            pass
        if not config.EXTERNAL_MONITOR_MODE:
            analysis_worker.stop()
            capture_worker.stop()
            analysis_worker.join(timeout=2.0)
            capture_worker.join(timeout=2.0)
        try:
            await loop.run_in_executor(None, discovery.unregister)
        except Exception as exc:
            print(f'[WARN] mDNS shutdown could not complete: {exc}',flush=True)
        print('[INFO] Pipeline stopped.',flush=True)
app=FastAPI(title='AUTONOMOUS Driver Safety API',version='3.0.0',lifespan=lifespan)
app.add_middleware(CORSMiddleware,allow_origins=[],allow_origin_regex=_CORS_ORIGIN_REGEX,allow_credentials=True,allow_methods=['*'],allow_headers=['*'])
def status_payload():
    state=get_runtime_state()
    monitoring=events.get_monitoring_state()
    external_monitor_online=monitoring['camera_active']
    backend_camera_online=state['camera_online'] and not _external_monitor_claimed
    camera_online=backend_camera_online or external_monitor_online
    ai_engine_ready=(analysis_worker.ready and not _external_monitor_claimed) or external_monitor_online
    return {
        'status':'ok' if camera_online and ai_engine_ready else 'degraded',
        'connection':'active',
        'camera':'online' if camera_online else 'offline',
        'camera_display':False,
        'ai_engine':'ready' if ai_engine_ready else 'not_ready',
        'source':state['source'] if backend_camera_online else (
            'external monitor process' if monitoring['camera_active'] else state['source']
        ),
        'camera_owner':'external_monitor' if _external_monitor_claimed else 'backend',
        'detail':state['detail'] if backend_camera_online else (
            'Receiving timestamped detector samples from the local monitor process.'
            if monitoring['camera_active'] else state['detail']
        ),
        'fps':state['fps'],
        'websocket_clients':events.connection_count(),
        'latest_event':events.get_latest_event(),
        'face_detected':monitoring['face_detected'],
        'face_box':monitoring['face_box'],
        'face_confidence':monitoring['face_confidence'],
        'eye_landmarks_available':monitoring['eye_landmarks_available'],
        'left_ear':monitoring['left_ear'],
        'right_ear':monitoring['right_ear'],
        'eye_signal':monitoring['eye_signal'],
        'ear':monitoring['eye_signal'],
        'eye_closure_duration':monitoring['eye_closure_duration'],
        'drowsiness_detected':monitoring['drowsiness_detected'],
        'drowsiness_count':monitoring['drowsiness_count'],
        'distraction_detected':monitoring['distraction_detected'],
        'distraction_count':monitoring['distraction_count'],
        'phone_detected':monitoring['phone_detected'],
        'phone_confidence':monitoring['phone_confidence'],
        'phone_box':monitoring['phone_box'],
        'head_pose':monitoring['head_pose'],
        'detection_status':monitoring['detection_status'],
        'emergency_contact_configured':bool(notifications.get_contact().get('enabled')),
        'timestamp':monitoring['timestamp'] or datetime.now(timezone.utc).isoformat()
    }
@app.get('/')
def home(): return {'status':'connected','device':'AUTONOMOUS','message':'AI monitoring active. Local camera preview available at /video.','endpoints':['/health','/status','/history','/emergency-contact','/ws/events']}
@app.get('/health')
def health(): return status_payload()
@app.get('/status')
def status(): return status_payload()

def _mjpeg_frame_generator():
    """Stream the existing AI camera frames as MJPEG."""
    while True:
        frame = analysis_worker.latest_annotated()
        if frame is None:
            frame = capture_worker.latest()

        if frame is None:
            time.sleep(0.1)
            continue

        ok, encoded = cv2.imencode(
            ".jpg", frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), 75]
        )

        if ok:
            yield (
                b"--frame\\r\\n"
                b"Content-Type: image/jpeg\\r\\n\\r\\n"
                + encoded.tobytes()
                + b"\\r\\n"
            )

        time.sleep(0.1)


@app.get('/video')
def video():
    if config.EXTERNAL_MONITOR_MODE:
        raise HTTPException(
            status_code=503,
            detail="Camera is managed by the external monitor."
        )

    if capture_worker.latest() is None:
        raise HTTPException(
            status_code=503,
            detail="Camera is not ready. Try again shortly."
        )

    return StreamingResponse(
        _mjpeg_frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no"
        }
    )

@app.get('/history')
def history(limit:int=Query(default=120,ge=1,le=3600)):
    data=events.get_history(limit)
    monitoring=events.get_monitoring_state()
    saved_events=[]
    for record in events.get_saved_drowsiness_events(limit):
        saved_events.append({
            **record,
            'type':'detection_confirmed',
            'event':record['event_type'],
            'duration':record['eye_closure_duration'],
            'confirmed':record['status']=='confirmed',
            'details':record['event_description'],
        })
    return {
        'count':len(data),
        'drowsiness_count':events.get_drowsiness_count(),
        'distraction_count':monitoring['distraction_count'],
        'data':data,
        'events':saved_events
    }
@app.post('/internal/monitoring')
def ingest_monitoring(payload:MonitoringSample,request:Request):
    _require_loopback(request)
    ear=payload.ear if payload.ear is not None else payload.eye_signal
    if ear is not None and not math.isfinite(ear):
        raise HTTPException(status_code=422,detail='EAR measurements must be finite numbers.')
    eye_measurements=(payload.left_ear,payload.right_ear)
    if any(value is not None and not math.isfinite(value) for value in eye_measurements):
        raise HTTPException(status_code=422,detail='Eye measurements must be finite numbers.')
    if payload.eye_landmarks_available and ear is None:
        raise HTTPException(status_code=422,detail='Valid eye landmarks require a measured EAR value.')
    if payload.eye_landmarks_available and any(value is None for value in eye_measurements):
        raise HTTPException(status_code=422,detail='Valid eye landmarks require left and right EAR values.')
    if not payload.eye_landmarks_available and ear is not None:
        raise HTTPException(status_code=422,detail='EAR cannot be supplied when eye landmarks are unavailable.')
    if payload.eye_landmarks_available and not payload.face_detected:
        raise HTTPException(status_code=422,detail='Eye landmarks require a detected face.')
    if payload.timestamp.tzinfo is None:
        raise HTTPException(status_code=422,detail='Detection timestamps must include a timezone.')
    sample_time=payload.timestamp.astimezone(timezone.utc)
    sample_age=(datetime.now(timezone.utc)-sample_time).total_seconds()
    if sample_age < -5.0 or sample_age > 5.0:
        raise HTTPException(status_code=422,detail='Detection sample timestamp is stale or in the future.')
    timestamp=sample_time.isoformat().replace('+00:00','Z')
    event=payload.model_dump()
    event.update({
        'type':'eye_signal' if ear is not None else 'monitoring_update',
        'timestamp':timestamp,
        'eye_signal':ear,
        'ear':ear,
        'camera_active':True,
        'face_confidence':None,
        'detection_status':payload.detection_status or (
            'drowsiness_and_distraction' if payload.drowsiness_detected and payload.distraction_detected
            else 'drowsiness' if payload.drowsiness_detected
            else 'distraction' if payload.distraction_detected
            else 'face_missing' if not payload.face_detected
            else 'eyes_unavailable' if not payload.eye_landmarks_available
            else 'monitoring'
        ),
    })
    events.broadcast(event,source='external')
    state=events.get_monitoring_state()
    return {'accepted':True,'timestamp':state['timestamp'],'face_detected':state['face_detected']}
@app.post('/internal/monitoring/claim')
def claim_external_monitor(request:Request):
    global _external_monitor_claimed
    _require_loopback(request)
    if not _external_monitor_claimed:
        analysis_worker.stop()
        capture_worker.stop()
        if analysis_worker.is_alive():
            analysis_worker.join(timeout=3.0)
        if capture_worker.is_alive():
            capture_worker.join(timeout=3.0)
        if analysis_worker.is_alive() or capture_worker.is_alive():
            raise HTTPException(status_code=503,detail='Backend camera workers did not stop cleanly.')
        _external_monitor_claimed=True
        print('[INFO] Camera ownership handed to the external monitor process.',flush=True)
    return {'accepted':True,'camera_owner':'external_monitor'}
@app.get('/emergency-contact')
def read_contact(): return notifications.get_contact()
@app.post('/emergency-contact')
def set_contact(payload:ContactRequest):
    try: return {'saved':True,'contact':notifications.save_contact(payload.phone_number,payload.enabled)}
    except ValueError as exc: raise HTTPException(status_code=400,detail=str(exc))
@app.websocket('/ws/events')
async def websocket_endpoint(websocket:WebSocket):
    await websocket.accept()
    events.register(websocket)
    print(f'[INFO] Flutter WebSocket connected. clients={events.connection_count()}',flush=True)
    try:
        latest_event=events.get_latest_event()
        if latest_event:
            await websocket.send_json(latest_event)
        while True:
            await asyncio.sleep(20)
            await websocket.send_json({'type':'ping'})
    except (WebSocketDisconnect,OSError,RuntimeError):
        pass
    finally: events.unregister(websocket)
    print(f'[INFO] Flutter WebSocket disconnected. clients={events.connection_count()}',flush=True)
if __name__=='__main__':
    import uvicorn; uvicorn.run(app,host='0.0.0.0',port=8000)
