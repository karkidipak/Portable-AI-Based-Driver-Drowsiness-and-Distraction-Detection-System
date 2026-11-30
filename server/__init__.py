"""AUTONOMOUS driver-monitoring server package.

Modules
    config       all tunables and camera-source resolution
    camera       webcam, DroidCam HTTP and video-file frame sources
    frame_hub    single-frame publish/subscribe between threads and clients
    placeholder  status frames used while the camera is unavailable
    geometry     facial landmark measurements
    detector     drowsiness, yawning, distraction and phone detection
    overlay      on-frame HUD drawing
    worker       capture and analysis threads
    stream       async MJPEG multipart generator
    events       WebSocket fan-out for warning events
"""

__all__ = [
    "camera",
    "config",
    "detector",
    "events",
    "frame_hub",
    "geometry",
    "overlay",
    "placeholder",
    "stream",
    "worker",
]
