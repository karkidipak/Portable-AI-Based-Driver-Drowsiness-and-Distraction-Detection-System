import time

import cv2
import numpy as np

CONFIGS = [
    ("MSMF", cv2.CAP_MSMF),
    ("DSHOW", cv2.CAP_DSHOW),
    ("ANY", cv2.CAP_ANY),
]

lines = []


def attempt(label, backend, warmup_retries=25):
    cap = cv2.VideoCapture(0, backend)
    if not cap.isOpened():
        lines.append(label + " -> not opened")
        cap.release()
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    ok_count = 0
    first_ok = None
    mean_value = None
    for index in range(warmup_retries):
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            ok_count += 1
            if first_ok is None:
                first_ok = index
                mean_value = float(np.mean(frame))
        time.sleep(0.05)

    lines.append(
        label
        + " -> opened, successful_reads="
        + str(ok_count)
        + "/"
        + str(warmup_retries)
        + " first_ok_at="
        + str(first_ok)
        + " mean="
        + str(mean_value)
    )
    cap.release()


for name, backend in CONFIGS:
    attempt(name, backend)

with open("_cam_probe_out.txt", "w", encoding="utf-8") as handle:
    handle.write("\n".join(lines) + "\n")
print("\n".join(lines))
