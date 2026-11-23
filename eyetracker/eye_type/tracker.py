"""MediaPipe Face Landmarker adapter.

The rest of the app only sees iris ratios, a blink flag, and a head-pose
proxy. Swapping this file for another tracker should not change the keyboard.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from eye_type.geometry import (
    LEFT_INNER,
    LEFT_IRIS,
    LEFT_OUTER,
    RIGHT_INNER,
    RIGHT_IRIS,
    RIGHT_OUTER,
    Landmark,
    both_eye_ratios,
    head_proxies,
    is_blink,
    pixel,
)
from eye_type.head_box import face_rect

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"


def _prepare_runtime() -> None:
    """MediaPipe imports Matplotlib. Give it a cache dir so startup stays quiet."""
    cache = Path.home() / ".cache" / "eyetype"
    try:
        cache.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    os.environ.setdefault("MPLCONFIGDIR", str(cache))


@dataclass
class GazeSample:
    face_found: bool
    valid: bool
    blink: bool
    hx: float = 0.0
    hy: float = 0.0
    confidence: float = 0.0
    yaw_proxy: float = 0.0
    pitch_proxy: float = 0.0
    left_iris: tuple[int, int] | None = None
    right_iris: tuple[int, int] | None = None
    left_corners: tuple[tuple[int, int], tuple[int, int]] | None = None
    right_corners: tuple[tuple[int, int], tuple[int, int]] | None = None
    frame_size: tuple[int, int] = (0, 0)
    face_rect: tuple[float, float, float, float] | None = None


def ensure_model(path: Path = MODEL_PATH) -> Path:
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Face Landmarker model to {path} ...")
    try:
        urllib.request.urlretrieve(MODEL_URL, path)
    except Exception as exc:
        if path.exists():
            path.unlink()
        raise RuntimeError(
            f"Could not download the Face Landmarker model from {MODEL_URL}. ({exc})"
        ) from exc
    print("Model ready.")
    return path


def _as_landmarks(face) -> list[Landmark]:
    return [Landmark(point.x, point.y, getattr(point, "z", 0.0)) for point in face]


class GazeTracker:
    def __init__(self, model_path: Path | None = None):
        _prepare_runtime()
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import (
            FaceLandmarker,
            FaceLandmarkerOptions,
            RunningMode,
        )

        self._mp = mp
        path = ensure_model(model_path or MODEL_PATH)
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)
        self._timestamp_ms = 0

    def close(self) -> None:
        self._landmarker.close()

    def process(self, frame_bgr: np.ndarray) -> GazeSample:
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        self._timestamp_ms += 33
        result = self._landmarker.detect_for_video(mp_image, self._timestamp_ms)
        if not result.face_landmarks:
            return GazeSample(False, False, False, frame_size=(width, height))

        landmarks = _as_landmarks(result.face_landmarks[0])
        if len(landmarks) <= RIGHT_IRIS:
            return GazeSample(True, False, False, frame_size=(width, height))
        blink = is_blink(landmarks)
        ratios = both_eye_ratios(landmarks)
        yaw_proxy, pitch_proxy = head_proxies(landmarks)
        bounds = face_rect(landmarks)
        face = (bounds.x, bounds.y, bounds.w, bounds.h)
        left_iris = pixel(landmarks[LEFT_IRIS], width, height) if len(landmarks) > LEFT_IRIS else None
        right_iris = pixel(landmarks[RIGHT_IRIS], width, height) if len(landmarks) > RIGHT_IRIS else None
        corners_left = (
            pixel(landmarks[LEFT_OUTER], width, height),
            pixel(landmarks[LEFT_INNER], width, height),
        )
        corners_right = (
            pixel(landmarks[RIGHT_OUTER], width, height),
            pixel(landmarks[RIGHT_INNER], width, height),
        )
        if ratios is None or blink:
            return GazeSample(
                face_found=True,
                valid=False,
                blink=blink,
                yaw_proxy=yaw_proxy,
                pitch_proxy=pitch_proxy,
                confidence=0.2 if blink else 0.0,
                left_iris=left_iris,
                right_iris=right_iris,
                left_corners=corners_left,
                right_corners=corners_right,
                frame_size=(width, height),
                face_rect=face,
            )
        return GazeSample(
            face_found=True,
            valid=True,
            blink=False,
            hx=ratios[0],
            hy=ratios[1],
            confidence=0.95,
            yaw_proxy=yaw_proxy,
            pitch_proxy=pitch_proxy,
            left_iris=left_iris,
            right_iris=right_iris,
            left_corners=corners_left,
            right_corners=corners_right,
            frame_size=(width, height),
            face_rect=face,
        )
