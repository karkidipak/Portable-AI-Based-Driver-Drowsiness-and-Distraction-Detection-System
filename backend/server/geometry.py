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

LANDMARK_TOPOLOGIES = {
    "mediapipe": {
        "left_eye_corners": (33, 133),
        "left_eye_lids": ((160, 144), (158, 153)),
        "right_eye_corners": (362, 263),
        "right_eye_lids": ((385, 380), (387, 373)),
        "mouth_corners": (61, 291),
        "mouth_lips": ((13, 14), (82, 87)),
        "head_pose": (1, 152, 33, 263, 61, 291),
    },
    "face68": {
        "left_eye_corners": (36, 39),
        "left_eye_lids": ((37, 41), (38, 40)),
        "right_eye_corners": (42, 45),
        "right_eye_lids": ((43, 47), (44, 46)),
        "mouth_corners": (48, 54),
        "mouth_lips": ((62, 66), (63, 65)),
        "head_pose": (30, 8, 36, 45, 48, 54),
    },
}

LEFT_EYE_CORNERS = LANDMARK_TOPOLOGIES["mediapipe"]["left_eye_corners"]
LEFT_EYE_LIDS = LANDMARK_TOPOLOGIES["mediapipe"]["left_eye_lids"]
RIGHT_EYE_CORNERS = LANDMARK_TOPOLOGIES["mediapipe"]["right_eye_corners"]
RIGHT_EYE_LIDS = LANDMARK_TOPOLOGIES["mediapipe"]["right_eye_lids"]
MOUTH_CORNERS = LANDMARK_TOPOLOGIES["mediapipe"]["mouth_corners"]
MOUTH_LIPS = LANDMARK_TOPOLOGIES["mediapipe"]["mouth_lips"]
MODEL_LANDMARK_INDICES = LANDMARK_TOPOLOGIES["mediapipe"]["head_pose"]


def distance(point_a, point_b):
    return math.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])


def opening_ratio(points, corners, lid_pairs):
    """Height over width of an eye or mouth aperture."""
    width = distance(points[corners[0]], points[corners[1]])
    if width < 1:
        return 0.0
    height = sum(distance(points[a], points[b]) for a, b in lid_pairs)
    return height / (2.0 * width)


def eye_ratio(points, topology="mediapipe"):
    left, right = eye_ratios(points, topology)
    return (left + right) / 2.0


def eye_ratios(points, topology="mediapipe"):
    """Return left and right eye aspect ratios separately."""
    indices = LANDMARK_TOPOLOGIES[topology]
    left = opening_ratio(
        points, indices["left_eye_corners"], indices["left_eye_lids"]
    )
    right = opening_ratio(
        points, indices["right_eye_corners"], indices["right_eye_lids"]
    )
    return left, right


def mouth_ratio(points, topology="mediapipe"):
    indices = LANDMARK_TOPOLOGIES[topology]
    return opening_ratio(
        points, indices["mouth_corners"], indices["mouth_lips"]
    )


def head_pose(points, frame_width, frame_height, topology="mediapipe"):
    """Return (yaw, pitch) in degrees, or (None, None) if solvePnP fails."""
    landmark_indices = LANDMARK_TOPOLOGIES[topology]["head_pose"]
    image_points = np.array(
        [points[i] for i in landmark_indices], dtype=np.float64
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


def eye_landmark_indices(topology):
    indices = LANDMARK_TOPOLOGIES[topology]
    return (
        indices["left_eye_corners"]
        + tuple(index for pair in indices["left_eye_lids"] for index in pair)
        + indices["right_eye_corners"]
        + tuple(index for pair in indices["right_eye_lids"] for index in pair)
    )


def mouth_landmark_indices(topology):
    indices = LANDMARK_TOPOLOGIES[topology]
    return indices["mouth_corners"] + tuple(
        index for pair in indices["mouth_lips"] for index in pair
    )


def head_pose_landmark_indices(topology):
    return LANDMARK_TOPOLOGIES[topology]["head_pose"]
