"""Private camera capture and AI analysis; frames are never streamed."""
from server import hardware
import threading, time
from datetime import datetime, timezone
from . import camera, config, events, overlay
from .updated_detector import DriverDetector
_state_lock=threading.Lock()
_state={"camera_online":False,"source":"not connected","detail":"Waiting for capture thread.","fps":0.0}
def get_runtime_state():
    with _state_lock: return dict(_state)
def _set_state(**values):
    with _state_lock: _state.update(values)
class CaptureWorker(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True,name="capture"); self._stop_event=threading.Event(); self._lock=threading.Lock(); self._frame=None; self._frame_sequence=0
    def stop(self): self._stop_event.set()
    def latest(self):
        with self._lock: return None if self._frame is None else self._frame.copy()
    def latest_with_sequence(self):
        with self._lock:
            return (None if self._frame is None else self._frame.copy(), self._frame_sequence)
    def _clear_frame(self):
        with self._lock: self._frame=None
    def run(self):
        while not self._stop_event.is_set():
            source=camera.open_first_available(lambda label: print("[INFO] Trying camera source: "+label,flush=True))
            if source is None:
                self._clear_frame()
                _set_state(camera_online=False,source="no source",detail="No camera produced a usable image. Check permissions/privacy shutter and verify that the camera is not returning a black frame."); self._stop_event.wait(config.RECONNECT_DELAY_SECONDS); continue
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
                    with self._lock:
                        self._frame=frame
                        self._frame_sequence+=1
            finally:
                source.release()
                self._clear_frame()
            _set_state(camera_online=False,detail="Camera stopped sending frames. Reconnecting..."); self._stop_event.wait(config.RECONNECT_DELAY_SECONDS)
class AnalysisWorker(threading.Thread):
    def __init__(self,capture,on_event=None,enable_phone=True):
        super().__init__(daemon=True,name="analysis"); self._capture=capture; self._stop_event=threading.Event(); self._on_event=on_event; self._enable_phone=enable_phone; self._detector=None; self._ready=threading.Event(); self._fps=0.0; self._preview_lock=threading.Lock(); self._annotated_frame=None
    @property
    def ready(self): return self._ready.is_set()
    def stop(self): self._stop_event.set()
    def latest_annotated(self):
        with self._preview_lock:
            return None if self._annotated_frame is None else self._annotated_frame.copy()
    def _emit_status(self, detection_status, camera_active):
        if self._on_event is None:
            return
        self._on_event({
            "type":"monitoring_update",
            "face_detected":False,
            "face_box":None,
            "face_confidence":None,
            "eye_landmarks_available":False,
            "left_ear":None,
            "right_ear":None,
            "eye_signal":None,
            "ear":None,
            "eye_closure_duration":0.0,
            "drowsiness_detected":False,
            "distraction_detected":False,
            "head_pose":None,
            "camera_active":camera_active,
            "timestamp":datetime.now(timezone.utc).isoformat().replace("+00:00","Z"),
            "detection_status":detection_status,
        })
    def run(self):
        self._detector=DriverDetector(use_phone_model=self._enable_phone)
        try: loaded=self._detector.load()
        except Exception as exc:
            print("[ERROR] Could not load AI models: "+repr(exc),flush=True)
            self._emit_status("model_error",get_runtime_state()["camera_online"])
            return
        if not loaded:
            _set_state(detail="Face model missing at Function_Tests/face_landmarker.task"); print("[ERROR] Face landmarker model not found.",flush=True)
            self._emit_status("model_error",get_runtime_state()["camera_online"])
            return
        self._ready.set(); print("[INFO] AI models ready. No video is streamed or stored.",flush=True); previous=time.perf_counter()
        last_status_emit=0.0
        last_frame_sequence=-1
        try:
            while not self._stop_event.is_set():
                frame, frame_sequence=self._capture.latest_with_sequence()
                if frame is None:
                    now=time.perf_counter()
                    if now-last_status_emit>=0.5:
                        self._emit_status("camera_offline",False)
                        last_status_emit=now
                    time.sleep(.05); continue
                if frame_sequence == last_frame_sequence:
                    time.sleep(.002); continue
                last_frame_sequence=frame_sequence
                try: result=self._detector.process(frame)
                except Exception as exc:
                    print("[WARN] Detection/model error: "+repr(exc),flush=True)
                    now=time.perf_counter()
                    if now-last_status_emit>=0.5:
                        self._emit_status("model_error",True)
                        last_status_emit=now
                    time.sleep(.05); continue
                if not result.found_face or result.eye_status.startswith("OPEN"):
                    events.clear_latest_event()
                now=time.perf_counter(); delta=now-previous; previous=now
                if delta>0:
                    instant=1/delta; self._fps=instant if not self._fps else self._fps*.85+instant*.15; _set_state(fps=round(self._fps,1))
                # Update physical warnings from the live AI result.
                yawn_detected = (
                    result.mouth_open_duration >= config.YAWN_SECONDS
                )
                hardware.update_alert(
                    drowsiness=result.drowsiness_detected or yawn_detected,
                    distraction=result.distraction_detected,
                    phone=result.phone_detected,
                )

                if self._on_event:
                    for event in result.events: self._on_event(event)

                # Draw on a separate frame; never modify the capture buffer.
                preview = overlay.draw_ai_preview(frame.copy(), result, self._fps)
                with self._preview_lock:
                    self._annotated_frame = preview

                time.sleep(.005)
        finally: self._detector.close()
