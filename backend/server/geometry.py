"""Geometric helpers for facial landmark analysis.

Pure functions over landmark positions, so they can be unit tested without a
camera or a model.
"""

import math

import cv2
import numpy as np

# 3D reference points in millimetres for a generic face, used by solvePnP.
MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0),
    ],
    dtype=np.float64,
)

MODEL_LANDMARK_INDICES = (1, 152, 33, 263, 61, 291)

LEFT_EYE_CORNERS = (33, 133)
LEFT_EYE_LIDS = ((160, 144), (158, 153))
RIGHT_EYE_CORNERS = (362, 263)
RIGHT_EYE_LIDS = ((385, 380), (387, 373))
MOUTH_CORNERS = (61, 291)
MOUTH_LIPS = ((13, 14), (82, 87))


def distance(point_a, point_b):
    return math.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])


def opening_ratio(points, corners, lid_pairs):
    """Height over width of an eye or mouth aperture."""
    width = distance(points[corners[0]], points[corners[1]])
    if width < 1:
        return 0.0
    height = sum(distance(points[a], points[b]) for a, b in lid_pairs)
    return height / (2.0 * width)


def eye_ratio(points):
    left, right = eye_ratios(points)
    return (left + right) / 2.0


def eye_ratios(points):
    """Return left and right eye aspect ratios separately."""
    left = opening_ratio(points, LEFT_EYE_CORNERS, LEFT_EYE_LIDS)
    right = opening_ratio(points, RIGHT_EYE_CORNERS, RIGHT_EYE_LIDS)
    return left, right


def mouth_ratio(points):
    return opening_ratio(points, MOUTH_CORNERS, MOUTH_LIPS)


def head_pose(points, frame_width, frame_height):
    """Return (yaw, pitch) in degrees, or (None, None) if solvePnP fails."""
    image_points = np.array(
        [points[i] for i in MODEL_LANDMARK_INDICES], dtype=np.float64
    )
    focal_length = float(frame_width)
    camera_matrix = np.array(
        [
            [focal_length, 0, frame_width / 2.0],
            [0, focal_length, frame_height / 2.0],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    distortion = np.zeros((4, 1), dtype=np.float64)
    try:
        success, rvec, _ = cv2.solvePnP(
            MODEL_POINTS,
            image_points,
            camera_matrix,
            distortion,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return None, None
        rotation_matrix, _ = cv2.Rodrigues(rvec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_matrix)
        return float(angles[1]), float(angles[0])
    except cv2.error:
        return None, None
