"""Async MJPEG multipart generation for the /video endpoint.

Two things matter for browsers to actually paint this:
1. the response must begin with a boundary immediately, and
2. it must never go silent, otherwise the <img> element sits on its last frame
   or shows nothing at all.

So the generator always has a frame to send: the newest camera frame when the
camera is live, and a generated status card when it is not.
"""

import asyncio

from . import config, placeholder
from .frame_hub import hub

BOUNDARY = b"--frame\r\n"
PART_HEADER = b"Content-Type: image/jpeg\r\n"


def _part(jpeg_bytes):
    return (
        BOUNDARY
        + PART_HEADER
        + b"Content-Length: "
        + str(len(jpeg_bytes)).encode()
        + b"\r\n\r\n"
        + jpeg_bytes
        + b"\r\n"
    )


def _offline_jpeg():
    description = hub.describe()
    detail = description["detail"] or "No camera is delivering frames."
    jpeg = placeholder.status_jpeg(detail)
    if jpeg is None:
        return None
    return jpeg


async def mjpeg_stream():
    """Yield multipart MJPEG chunks forever, paced to the target frame rate."""
    interval = config.STREAM_INTERVAL_SECONDS
    last_version = -1

    while True:
        jpeg, version = hub.wait_for_next(last_version, interval)

        if jpeg is None:
            # Camera is down: keep the connection alive with a status card.
            jpeg = await asyncio.to_thread(_offline_jpeg)
            if jpeg is None:
                await asyncio.sleep(interval)
                continue
            yield _part(jpeg)
            await asyncio.sleep(0.5)
            continue

        if version != last_version:
            last_version = version
            yield _part(jpeg)

        await asyncio.sleep(interval)
