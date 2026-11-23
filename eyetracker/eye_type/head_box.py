"""Keep the head in one place while calibration samples are collected.

The first box is a guide. Once the face sits inside it, that pose is locked
and later frames count only if the face stays in the locked box.
"""

from __future__ import annotations

from dataclasses import dataclass

from eye_type.geometry import Landmark


@dataclass(frozen=True)
class NormRect:
    x: float
    y: float
    w: float
    h: float

    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2.0, self.y + self.h / 2.0

    def contains_point(self, px: float, py: float) -> bool:
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h


# Where the face should sit in the camera frame before the pose is locked.
GUIDE = NormRect(0.18, 0.05, 0.64, 0.90)


def face_rect(landmarks: list[Landmark]) -> NormRect:
    xs = [point.x for point in landmarks]
    ys = [point.y for point in landmarks]
    x0 = max(0.0, min(xs) - 0.02)
    y0 = max(0.0, min(ys) - 0.02)
    x1 = min(1.0, max(xs) + 0.02)
    y1 = min(1.0, max(ys) + 0.02)
    return NormRect(x0, y0, max(0.01, x1 - x0), max(0.01, y1 - y0))


def inside_guide(face: NormRect) -> bool:
    cx, cy = face.center()
    gx, gy = GUIDE.center()
    return (
        abs(cx - gx) < 0.14
        and abs(cy - gy) < 0.16
        and 0.18 < face.w < 0.72
        and 0.24 < face.h < 0.96
    )


@dataclass
class HeadLock:
    box: NormRect
    yaw: float
    pitch: float
    face_w: float
    face_h: float


def lock_from(face: NormRect, yaw: float, pitch: float) -> HeadLock:
    margin_x = face.w * 0.16
    margin_y = face.h * 0.10
    box = NormRect(
        face.x - margin_x,
        face.y - margin_y,
        face.w + 2 * margin_x,
        face.h + 2 * margin_y,
    )
    return HeadLock(box, yaw, pitch, face.w, face.h)


def inside_lock(face: NormRect, yaw: float, pitch: float, lock: HeadLock) -> bool:
    cx, cy = face.center()
    center_ok = lock.box.contains_point(cx, cy)
    size_ok = abs(face.w - lock.face_w) <= lock.face_w * 0.18 and abs(face.h - lock.face_h) <= lock.face_h * 0.18
    pose_ok = abs(yaw - lock.yaw) < 0.06 and abs(pitch - lock.pitch) < 0.05
    return center_ok and size_ok and pose_ok
