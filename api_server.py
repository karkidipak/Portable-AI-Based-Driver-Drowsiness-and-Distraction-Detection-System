"""AUTONOMOUS driver safety API. Camera frames are processed locally, never streamed."""
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime,timezone
from dotenv import load_dotenv
load_dotenv()  # Read private Twilio credentials from the project .env file.
from fastapi import FastAPI,WebSocket,WebSocketDisconnect,HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel,Field
from server import events,notifications
from server.worker import AnalysisWorker,CaptureWorker,get_runtime_state
capture_worker=CaptureWorker(); analysis_worker=AnalysisWorker(capture_worker,on_event=events.broadcast)
class ContactRequest(BaseModel):
    phone_number:str=Field(...,description='International format, e.g. +821043842205')
    enabled:bool=True
@asynccontextmanager
async def lifespan(app):
    events.bind_loop(asyncio.get_running_loop()); print('[INFO] Starting private camera-to-AI pipeline...',flush=True); capture_worker.start(); analysis_worker.start()
    try: yield
    finally: capture_worker.stop(); analysis_worker.stop(); print('[INFO] Pipeline stopped.',flush=True)
app=FastAPI(title='AUTONOMOUS Driver Safety API',version='3.0.0',lifespan=lifespan)
app.add_middleware(CORSMiddleware,allow_origins=['*'],allow_credentials=True,allow_methods=['*'],allow_headers=['*'])
def status_payload():
    state=get_runtime_state(); return {'status':'ok' if state['camera_online'] and analysis_worker.ready else 'degraded','connection':'active','camera':'online' if state['camera_online'] else 'offline','camera_display':False,'ai_engine':'ready' if analysis_worker.ready else 'not_ready','source':state['source'],'detail':state['detail'],'fps':state['fps'],'websocket_clients':events.connection_count(),'latest_event':events.get_latest_event(),'emergency_contact_configured':bool(notifications.get_contact().get('enabled')),'timestamp':datetime.now(timezone.utc).isoformat()}
@app.get('/')
def home(): return {'status':'connected','device':'AUTONOMOUS','message':'AI monitoring active. Camera frames are processed locally and never streamed.','endpoints':['/health','/status','/emergency-contact','/ws/events']}
@app.get('/health')
def health(): return status_payload()
@app.get('/status')
def status(): return status_payload()
@app.get('/emergency-contact')
def read_contact(): return notifications.get_contact()
@app.post('/emergency-contact')
def set_contact(payload:ContactRequest):
    try: return {'saved':True,'contact':notifications.save_contact(payload.phone_number,payload.enabled)}
    except ValueError as exc: raise HTTPException(status_code=400,detail=str(exc))
@app.websocket('/ws/events')
async def websocket_endpoint(websocket:WebSocket):
    await websocket.accept(); events.register(websocket); print('[INFO] Flutter WebSocket connected.',flush=True)
    latest_event=events.get_latest_event()
    if latest_event:
        await websocket.send_json(latest_event)
    try:
        while True: await asyncio.sleep(20); await websocket.send_json({'type':'ping'})
    except (WebSocketDisconnect,ConnectionResetError): pass
    finally: events.unregister(websocket)
if __name__=='__main__':
    import uvicorn; uvicorn.run(app,host='0.0.0.0',port=8000)
