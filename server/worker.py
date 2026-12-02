"""Private camera capture and AI analysis; frames are never streamed."""
import threading, time
import cv2
from . import camera, config, events
from .detector import DriverDetector
_state_lock=threading.Lock()
_state={"camera_online":False,"source":"not connected","detail":"Waiting for capture thread.","fps":0.0}
def get_runtime_state():
    with _state_lock: return dict(_state)
def _set_state(**values):
    with _state_lock: _state.update(values)
class CaptureWorker(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True,name="capture"); self._stop_event=threading.Event(); self._lock=threading.Lock(); self._frame=None
    def stop(self): self._stop_event.set()
    def latest(self):
        with self._lock: return None if self._frame is None else self._frame.copy()
    def run(self):
        while not self._stop_event.is_set():
            source=camera.open_first_available(lambda label: print("[INFO] Trying camera source: "+label,flush=True))
            if source is None:
                _set_state(camera_online=False,source="no source",detail="No camera answered. Check DroidCam or USB webcam."); self._stop_event.wait(config.RECONNECT_DELAY_SECONDS); continue
            _set_state(camera_online=True,source=source.label,detail=source.detail)
            print("[INFO] Camera active for local AI processing only: "+source.label,flush=True)
            last=time.perf_counter()
            try:
                while not self._stop_event.is_set():
                    ok,frame=source.read(); now=time.perf_counter()
                    if not ok or frame is None:
                        if now-last>config.CAMERA_STALL_SECONDS: break
                        time.sleep(.05); continue
                    last=now
                    with self._lock: self._frame=frame
            finally: source.release()
            _set_state(camera_online=False,detail="Camera stopped sending frames. Reconnecting..."); self._stop_event.wait(config.RECONNECT_DELAY_SECONDS)
class AnalysisWorker(threading.Thread):
    def __init__(self,capture,on_event=None,enable_phone=True):
        super().__init__(daemon=True,name="analysis"); self._capture=capture; self._stop_event=threading.Event(); self._on_event=on_event; self._enable_phone=enable_phone; self._detector=None; self._ready=threading.Event(); self._fps=0.0
    @property
    def ready(self): return self._ready.is_set()
    def stop(self): self._stop_event.set()
    def run(self):
        self._detector=DriverDetector(use_phone_model=self._enable_phone)
        try: loaded=self._detector.load()
        except Exception as exc: print("[ERROR] Could not load AI models: "+repr(exc),flush=True); return
        if not loaded:
            _set_state(detail="Face model missing at Function_Tests/face_landmarker.task"); print("[ERROR] Face landmarker model not found.",flush=True); return
        self._ready.set(); print("[INFO] AI models ready. No video is streamed or stored.",flush=True); previous=time.perf_counter()
        try:
            while not self._stop_event.is_set():
                frame=self._capture.latest()
                if frame is None: time.sleep(.05); continue
                try: result=self._detector.process(cv2.flip(cv2.resize(frame,(config.FRAME_WIDTH,config.FRAME_HEIGHT)),1))
                except Exception as exc: print("[WARN] Detection error: "+repr(exc),flush=True); time.sleep(.05); continue
                if not result.found_face or result.eye_status.startswith("OPEN"):
                    events.clear_latest_event()
                now=time.perf_counter(); delta=now-previous; previous=now
                if delta>0:
                    instant=1/delta; self._fps=instant if not self._fps else self._fps*.85+instant*.15; _set_state(fps=round(self._fps,1))
                if self._on_event:
                    for event in result.events: self._on_event(event)
                time.sleep(.005)
        finally: self._detector.close()
