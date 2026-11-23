"""Iris ratios and blink features from MediaPipe face landmarks.

Landmark indices follow the 478-point Face Landmarker mesh. Iris centers are
468 (left eye) and 473 (right eye).
"""

from __future__ import annotations

import math
from typing import Sequence

# Subject's left / right in the face-mesh index scheme.
LEFT_OUTER = 33
LEFT_INNER = 133
LEFT_LID_TOP = 159
LEFT_LID_BOTTOM = 145
LEFT_IRIS = 468
LEFT_IRIS_RING = (468, 469, 470, 471, 472)
LEFT_LID_TOPS = (159, 158, 160, 161, 157)
LEFT_LID_BOTTOMS = (145, 144, 153, 154, 163)
LEFT_EAR = (33, 160, 158, 133, 153, 144)

RIGHT_OUTER = 263
RIGHT_INNER = 362
RIGHT_LID_TOP = 386
RIGHT_LID_BOTTOM = 374
RIGHT_IRIS = 473
RIGHT_IRIS_RING = (473, 474, 475, 476, 477)
RIGHT_LID_TOPS = (386, 385, 387, 388, 384)
RIGHT_LID_BOTTOMS = (374, 373, 380, 381, 390)
RIGHT_EAR = (263, 387, 385, 362, 380, 373)

NOSE_TIP = 1
FOREHEAD = 10
CHIN = 152

# Yaw proxy above this means the face is turned too far for a still-head demo.
EXTREME_YAW_PROXY = 0.22


class Landmark:
    def __init__(self, x: float, y: float, z: float = 0.0):
        self.x = x
        self.y = y
        self.z = z


def _dist(a: Landmark, b: Landmark) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def eye_aspect_ratio(landmarks: Sequence[Landmark], indices: Sequence[int]) -> float:
    """Standard six-point eye aspect ratio. Lower means more closed."""
    p1, p2, p3, p4, p5, p6 = (landmarks[i] for i in indices)
    horizontal = _dist(p1, p4)
    if horizontal < 1e-6:
        return 0.0
    vertical = _dist(p2, p6) + _dist(p3, p5)
    return vertical / (2.0 * horizontal)


def is_blink(landmarks: Sequence[Landmark], threshold: float = 0.21) -> bool:
    left = eye_aspect_ratio(landmarks, LEFT_EAR)
    right = eye_aspect_ratio(landmarks, RIGHT_EAR)
    return left < threshold and right < threshold


def _axis_ratio(iris: Landmark, origin: Landmark, target: Landmark) -> float | None:
    """Project the iris onto the origin→target segment. 0 at origin, 1 at target."""
    vx = target.x - origin.x
    vy = target.y - origin.y
    length_sq = vx * vx + vy * vy
    if length_sq < 1e-8:
        return None
    return ((iris.x - origin.x) * vx + (iris.y - origin.y) * vy) / length_sq


def _mean_near(landmarks: Sequence[Landmark], indices: Sequence[int], anchor: Landmark, max_dist: float) -> Landmark:
    """Average landmarks that actually belong to this eye.

    Unused indices in a short test mesh sit at the origin. Ignoring those keeps
    a single iris point working, while a real face still averages the ring.
    """
    chosen = [anchor]
    for index in indices:
        point = landmarks[index]
        if point is anchor:
            continue
        if _dist(point, anchor) <= max_dist:
            chosen.append(point)
    return Landmark(
        sum(point.x for point in chosen) / len(chosen),
        sum(point.y for point in chosen) / len(chosen),
    )


def _as_indices(value: int | Sequence[int]) -> tuple[int, ...]:
    if isinstance(value, int):
        return (value,)
    return tuple(value)


def eye_gaze_ratio(
    landmarks: Sequence[Landmark],
    outer: int,
    inner: int,
    lid_top: int | Sequence[int],
    lid_bottom: int | Sequence[int],
    iris: int | Sequence[int],
) -> tuple[float, float] | None:
    """Horizontal and vertical iris ratios for one eye, each roughly 0–1.

    Horizontal 0 is one corner and 1 is the other. Callers choose the corner
    order. Vertical 0 is the upper lid. Nearby iris and lid points are averaged.
    """
    eye_width = _dist(landmarks[outer], landmarks[inner])
    if eye_width < 1e-4:
        return None
    iris_ids = _as_indices(iris)
    top_ids = _as_indices(lid_top)
    bottom_ids = _as_indices(lid_bottom)
    iris_point = _mean_near(landmarks, iris_ids, landmarks[iris_ids[0]], eye_width * 0.45)
    top = _mean_near(landmarks, top_ids, landmarks[top_ids[0]], eye_width * 0.8)
    bottom = _mean_near(landmarks, bottom_ids, landmarks[bottom_ids[0]], eye_width * 0.8)
    hx = _axis_ratio(iris_point, landmarks[outer], landmarks[inner])
    hy = _axis_ratio(iris_point, top, bottom)
    if hx is None or hy is None:
        return None
    return hx, hy


def both_eye_ratios(landmarks: Sequence[Landmark]) -> tuple[float, float] | None:
    """Average the two eyes. Fall back to whichever eye is measurable.

    Horizontal 0 is the image-left side of an eye and 1 is the image-right side.
    The right eye is measured inner→outer so a look toward the same side of the
    screen moves both ratios in the same direction. Outer→inner on both eyes
    would cancel the signal.
    """
    left = eye_gaze_ratio(
        landmarks, LEFT_OUTER, LEFT_INNER, LEFT_LID_TOPS, LEFT_LID_BOTTOMS, LEFT_IRIS_RING
    )
    right = eye_gaze_ratio(
        landmarks, RIGHT_INNER, RIGHT_OUTER, RIGHT_LID_TOPS, RIGHT_LID_BOTTOMS, RIGHT_IRIS_RING
    )
    if left and right:
        return (left[0] + right[0]) / 2.0, (left[1] + right[1]) / 2.0
    return left or right


def head_proxies(landmarks: Sequence[Landmark]) -> tuple[float, float]:
    """Coarse yaw/pitch from the nose relative to the eyes and face height.

    Both are 0-ish when the head matches a neutral frontal pose. They are not
    degrees. Callers compare them with the values recorded at calibration.
    """
    left = landmarks[LEFT_OUTER]
    right = landmarks[RIGHT_OUTER]
    eye_span = right.x - left.x
    if abs(eye_span) < 1e-6:
        eye_span = 1e-6
    mid_x = (left.x + right.x) / 2.0
    mid_y = (left.y + right.y) / 2.0
    yaw = (landmarks[NOSE_TIP].x - mid_x) / eye_span
    face_h = landmarks[CHIN].y - landmarks[FOREHEAD].y
    if abs(face_h) < 1e-6:
        face_h = 1e-6
    pitch = (landmarks[NOSE_TIP].y - mid_y) / face_h
    return yaw, pitch


def pixel(landmark: Landmark, width: int, height: int) -> tuple[int, int]:
    return int(landmark.x * width), int(landmark.y * height)
