"""Turn webcam frames into the model's 543-landmark format.

The camera frame is passed to MediaPipe exactly as captured (NOT mirrored).
Only the preview window is flipped, in diagnose_live.py.

Landmark layout expected by the model:
    face       0-467   (MediaPipe face mesh, 468 points)
    left_hand  468-488 (MediaPipe left hand, 21 points)
    pose       489-521 (MediaPipe pose, 33 points)
    right_hand 522-542 (MediaPipe right hand, 21 points)
Missing landmarks are NaN.

The four live options (MIRROR_X, SWAP_HANDS, X_SCALE, FRAME_STRIDE) are read
from asl_live/config.py unless the caller passes them explicitly.
"""
import time

import cv2
import mediapipe as mp
import numpy as np

from . import config

N_LANDMARKS = 543
FACE = slice(0, 468)
LEFT_HAND = slice(468, 489)
POSE = slice(489, 522)
RIGHT_HAND = slice(522, 543)

# MediaPipe's own connection lists (indices inside one hand / one pose).
HAND_CONNECTIONS = mp.solutions.holistic.HAND_CONNECTIONS
POSE_CONNECTIONS = mp.solutions.holistic.POSE_CONNECTIONS


class WebcamLandmarks:
    """Thin wrapper around mp.solutions.holistic.Holistic."""

    def __init__(self, min_detection_confidence=0.5,
                 min_tracking_confidence=0.5, model_complexity=1):
        self._holistic = mp.solutions.holistic.Holistic(
            static_image_mode=False,       # video mode: tracking between frames
            model_complexity=model_complexity,
            smooth_landmarks=True,
            enable_segmentation=False,
            refine_face_landmarks=False,   # keep exactly 468 face points
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process(self, frame_bgr):
        """Return float32 [543, 3] for one BGR frame; undetected points are NaN."""
        if frame_bgr is None:
            raise ValueError("frame_bgr is None")

        # MediaPipe expects RGB. We do not flip the image.
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._holistic.process(rgb)

        out = np.full((N_LANDMARKS, 3), np.nan, dtype=np.float32)
        _fill_block(out, FACE, results.face_landmarks)
        _fill_block(out, LEFT_HAND, results.left_hand_landmarks)
        _fill_block(out, POSE, results.pose_landmarks)
        _fill_block(out, RIGHT_HAND, results.right_hand_landmarks)
        return out

    def close(self):
        self._holistic.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def _fill_block(out, block, landmarks):
    """Copy one MediaPipe landmark list into out[block]; leave NaN if None."""
    if landmarks is None:
        return
    points = np.array(
        [[lm.x, lm.y, lm.z] for lm in landmarks.landmark], dtype=np.float32
    )
    expected = out[block].shape[0]
    if points.shape[0] != expected:
        raise ValueError(
            f"MediaPipe returned {points.shape[0]} points, expected {expected}"
        )
    out[block] = points


def open_camera(index=None):
    """Open the configured camera and request the configured resolution."""
    index = config.CAMERA_INDEX if index is None else index
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, config.TARGET_FPS)
    # Keep only the newest frame in the driver queue, so recording stays live
    # even when MediaPipe processing is slower than the camera.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def apply_live_transforms(raw, mirror_x=None, swap_hands=None,
                          x_scale=None, frame_stride=None):
    """Apply the four config-driven options to one raw [T, 543, 3] sequence.

    Any argument left as None falls back to asl_live/config.py, so no option
    is hard-coded in the capture or diagnosis loops.

    Order does not change the result: mirroring, hand swapping, x scaling and
    frame striding all act independently on each frame.
    """
    mirror_x = config.MIRROR_X if mirror_x is None else bool(mirror_x)
    swap_hands = config.SWAP_HANDS if swap_hands is None else bool(swap_hands)
    x_scale = config.X_SCALE if x_scale is None else float(x_scale)
    frame_stride = (
        config.FRAME_STRIDE if frame_stride is None else int(frame_stride)
    )

    if x_scale <= 0 or not np.isfinite(x_scale):
        raise ValueError(f"x_scale must be positive, got {x_scale}")
    frame_stride = max(1, frame_stride)

    out = np.array(raw, dtype=np.float32, copy=True)

    # Keep every Nth frame. Raw clips stay untouched; only the copy is strided.
    if frame_stride > 1:
        out = out[::frame_stride].copy()

    # x -> 1 - x. NaN stays NaN because arithmetic on NaN gives NaN.
    if mirror_x:
        out[:, :, 0] = 1.0 - out[:, :, 0]

    # Swap the two 21-point hand blocks.
    if swap_hands:
        left = out[:, LEFT_HAND, :].copy()
        out[:, LEFT_HAND, :] = out[:, RIGHT_HAND, :]
        out[:, RIGHT_HAND, :] = left

    # Stretch x around the image centre. This fixes the aspect-ratio mismatch
    # between a portrait training video and a landscape laptop webcam.
    if x_scale != 1.0:
        out[:, :, 0] = 0.5 + (out[:, :, 0] - 0.5) * x_scale

    return out


def measure_fps(cap, seconds=2.0):
    """Read frames for a few seconds and return the measured capture rate."""
    start = time.monotonic()
    count = 0
    while time.monotonic() - start < seconds:
        ok, _ = cap.read()
        if not ok:
            break
        count += 1
    elapsed = time.monotonic() - start
    return count / elapsed if elapsed > 0 else 0.0


# ---------------------------------------------------------------------------
# Preview drawing helpers (display only; never used by the model)
# ---------------------------------------------------------------------------
def _pixel(raw, index, width, height):
    """Convert one normalised landmark to integer pixel coordinates."""
    return (
        int(round(float(raw[index, 0]) * (width - 1))),
        int(round(float(raw[index, 1]) * (height - 1))),
    )


def _is_visible(raw, index):
    return bool(np.isfinite(raw[index, :2]).all())


def _draw_block(frame, raw, block_start, connections, color, radius=2,
                num_points=21):
    """Draw one hand/pose block: connection lines plus joint dots."""
    height, width = frame.shape[:2]
    for a, b in connections:
        ia, ib = block_start + a, block_start + b
        if _is_visible(raw, ia) and _is_visible(raw, ib):
            cv2.line(
                frame, _pixel(raw, ia, width, height),
                _pixel(raw, ib, width, height), color, 2, cv2.LINE_AA,
            )
    for offset in range(num_points):
        i = block_start + offset
        if _is_visible(raw, i):
            cv2.circle(
                frame, _pixel(raw, i, width, height), radius, color, -1,
                cv2.LINE_AA,
            )


def draw_landmarks(frame, raw, show_face=True, show_pose=True):
    """Draw the landmarks from one [543, 3] frame onto a BGR frame in place."""
    height, width = frame.shape[:2]

    # Sparse face dots keep the preview readable and cheap.
    if show_face:
        for i in range(0, 468, 2):
            if _is_visible(raw, i):
                cv2.circle(
                    frame, _pixel(raw, i, width, height), 1,
                    (150, 150, 150), -1, cv2.LINE_AA,
                )

    if show_pose:
        # Pose block has 33 points, so use its own radius.
        pose_start = POSE.start
        for a, b in POSE_CONNECTIONS:
            ia, ib = pose_start + a, pose_start + b
            if _is_visible(raw, ia) and _is_visible(raw, ib):
                cv2.line(
                    frame, _pixel(raw, ia, width, height),
                    _pixel(raw, ib, width, height), (0, 220, 220), 2,
                    cv2.LINE_AA,
                )
        for offset in range(33):
            i = pose_start + offset
            if _is_visible(raw, i):
                cv2.circle(
                    frame, _pixel(raw, i, width, height), 2, (0, 220, 220),
                    -1, cv2.LINE_AA,
                )

    # Green = the model's left_hand block, blue = right_hand block.
    _draw_block(frame, raw, LEFT_HAND.start, HAND_CONNECTIONS,
                (0, 255, 0), radius=3)
    _draw_block(frame, raw, RIGHT_HAND.start, HAND_CONNECTIONS,
                (255, 120, 0), radius=3)
    return frame


def draw_text(frame, lines, origin=(10, 30), color=(255, 255, 255),
              scale=0.7, thickness=2):
    """Draw a small HUD. Each line gets a black outline so it stays readable."""
    x, y = origin
    line_height = int(30 * scale / 0.7)
    for line in lines:
        cv2.putText(frame, str(line), (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(frame, str(line), (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thickness, cv2.LINE_AA)
        y += line_height
    return frame


def draw_centered_text(frame, text, scale=2.0, color=(255, 255, 255)):
    """Draw one large centred message (used for the 3-2-1 countdown)."""
    height, width = frame.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 4)
    x = (width - tw) // 2
    y = (height + th) // 2
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), 8, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, 4, cv2.LINE_AA)
    return frame
