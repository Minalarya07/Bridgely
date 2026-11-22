"""Turn webcam frames into the model's 543-landmark format.

The camera frame is passed to MediaPipe exactly as captured (NOT mirrored).
Only the preview window is flipped, in diagnose_live.py.

Landmark layout expected by the model:
    face       0-467   (MediaPipe face mesh, 468 points)
    left_hand  468-488 (MediaPipe left hand, 21 points)
    pose       489-521 (MediaPipe pose, 33 points)
    right_hand 522-542 (MediaPipe right hand, 21 points)
Missing landmarks are NaN.

The five live options (MIRROR_X, SWAP_HANDS, X_SCALE, FRAME_STRIDE,
RESAMPLE) are read from asl_live/config.py unless the caller passes them
explicitly.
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
PROFILE_WINDOW = "ASL capture profile"

# MediaPipe's own connection lists (indices inside one hand / one pose).
HAND_CONNECTIONS = mp.solutions.holistic.HAND_CONNECTIONS
POSE_CONNECTIONS = mp.solutions.holistic.POSE_CONNECTIONS


class WebcamLandmarks:
    """Thin wrapper around mp.solutions.holistic.Holistic."""

    def __init__(self, min_detection_confidence=0.5,
                 min_tracking_confidence=0.5, model_complexity=None):
        if model_complexity is None:
            model_complexity = config.HOLISTIC_MODEL_COMPLEXITY
        self.model_complexity = int(model_complexity)
        self._holistic = mp.solutions.holistic.Holistic(
            static_image_mode=False,       # video mode: tracking between frames
            model_complexity=self.model_complexity,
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


def resample_sequence(raw, timestamps, target_fps=None):
    """Linearly interpolate a [T, 543, 3] clip onto a uniform timeline.

    Args:
        raw: landmarks for T frames.
        timestamps: T capture times in seconds (relative order is what matters).
        target_fps: output rate; defaults to config.RESAMPLE_FPS (~30).

    The output starts at the first timestamp and ends at the last one. A
    coordinate that is NaN in the frames used for a blend stays NaN, so a
    missing hand is never invented. The interpolation is vectorised over all
    543 points and x/y/z at once.
    """
    target_fps = config.RESAMPLE_FPS if target_fps is None else float(target_fps)
    if not np.isfinite(target_fps) or target_fps <= 0:
        raise ValueError(f"target_fps must be positive, got {target_fps}")

    raw = np.asarray(raw, dtype=np.float32)
    t = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if raw.ndim != 3 or raw.shape[1:] != (N_LANDMARKS, 3):
        raise ValueError(f"raw must have shape [T, 543, 3], got {raw.shape}")
    if t.size != raw.shape[0]:
        raise ValueError(
            f"got {t.size} timestamps for {raw.shape[0]} frames"
        )
    if raw.shape[0] < 2:
        return raw.copy()
    if not np.isfinite(t).all():
        raise ValueError("timestamps contain NaN or infinity")

    # Work relative to the first frame and force strictly increasing times.
    # Duplicate timestamps get a tiny offset; this keeps searchsorted happy.
    t = t - t[0]
    t = np.maximum.accumulate(t)
    for i in range(1, t.size):
        if t[i] <= t[i - 1]:
            t[i] = t[i - 1] + 1e-6

    duration = t[-1]
    if duration <= 0:
        return raw.copy()

    # floor (not round) keeps the last target time inside the recorded span.
    n = int(np.floor(duration * target_fps)) + 1
    target = np.arange(n, dtype=np.float64) / target_fps

    # Vectorised linear interpolation: find the right-hand sample for every
    # target time, then blend it with the previous sample.
    i1 = np.searchsorted(t, target, side="right")
    i1 = np.clip(i1, 1, t.size - 1)
    i0 = i1 - 1
    denom = t[i1] - t[i0]
    weight = np.where(denom > 0, (target - t[i0]) / denom, 0.0)

    v0 = raw[i0]  # [N, 543, 3]
    v1 = raw[i1]
    w = weight[:, None, None]
    blended = v0 + w * (v1 - v0)
    # At an exact sample time (weight 0) use v0 directly, so a NaN in the
    # next frame does not turn a good sample into NaN via 0 * NaN.
    out = np.where(w == 0, v0, blended).astype(np.float32)

    # Do not extrapolate beyond the recorded time span.
    out[target < t[0]] = np.nan
    out[target > t[-1]] = np.nan
    return out


def apply_live_transforms(raw, mirror_x=None, swap_hands=None,
                          x_scale=None, frame_stride=None,
                          timestamps=None, resample=None, resample_fps=None):
    """Apply the config-driven options to one raw [T, 543, 3] sequence.

    Any argument left as None falls back to asl_live/config.py, so no option
    is hard-coded in the capture or diagnosis loops.

    Resampling runs first, then frame striding, then the per-frame transforms.
    If resample=True but timestamps is None (an old Sprint B clip), the clip is
    left at its original timing instead of failing.
    """
    mirror_x = config.MIRROR_X if mirror_x is None else bool(mirror_x)
    swap_hands = config.SWAP_HANDS if swap_hands is None else bool(swap_hands)
    x_scale = config.X_SCALE if x_scale is None else float(x_scale)
    frame_stride = (
        config.FRAME_STRIDE if frame_stride is None else int(frame_stride)
    )
    resample = config.RESAMPLE if resample is None else bool(resample)
    resample_fps = (
        config.RESAMPLE_FPS if resample_fps is None else float(resample_fps)
    )

    if x_scale <= 0 or not np.isfinite(x_scale):
        raise ValueError(f"x_scale must be positive, got {x_scale}")
    frame_stride = max(1, frame_stride)

    out = np.array(raw, dtype=np.float32, copy=True)

    # Interpolate onto a uniform ~30 fps timeline when timestamps are available.
    if resample and timestamps is not None:
        out = resample_sequence(out, timestamps, target_fps=resample_fps)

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
        for i in range(0, 468, 6):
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


# ---------------------------------------------------------------------------
# Profiling: run with "python -m asl_live.capture"
# ---------------------------------------------------------------------------
def profile_capture(seconds=None, warmup=5, show=True):
    """Print per-frame timings for camera read, Holistic, transforms, preview.

    The reported total is the real live-loop cost. Run this before and after
    changing camera/model settings to see which part dominates.
    """
    seconds = config.PROFILE_SECONDS if seconds is None else seconds
    cap = open_camera()
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    landmarks = WebcamLandmarks()
    print(f"Camera {actual_w}x{actual_h} | Holistic model_complexity="
          f"{landmarks.model_complexity} | preview={show}")
    print("frame | read ms | holistic ms | transforms ms | preview ms | "
          "total ms | fps")
    print("-" * 88)

    rows = []
    try:
        # Let MediaPipe load its models and settle its tracker.
        for _ in range(warmup):
            ok, frame = cap.read()
            if not ok:
                break
            landmarks.process(frame)

        start = time.perf_counter()
        count = 0
        while time.perf_counter() - start < seconds:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            t1 = time.perf_counter()
            if not ok:
                break

            raw = landmarks.process(frame)
            t2 = time.perf_counter()

            # A one-frame sequence keeps the transform call realistic.
            apply_live_transforms(raw[None, ...], resample=False)
            t3 = time.perf_counter()

            if show:
                canvas = frame.copy()
                draw_landmarks(canvas, raw)
                canvas = cv2.flip(canvas, 1)
                draw_text(canvas, [f"profile {count:03d}"])
                cv2.imshow(PROFILE_WINDOW, canvas)
                key = cv2.waitKey(1) & 0xFF
            else:
                key = 255
            t4 = time.perf_counter()

            read_ms = (t1 - t0) * 1000.0
            holistic_ms = (t2 - t1) * 1000.0
            transform_ms = (t3 - t2) * 1000.0
            preview_ms = (t4 - t3) * 1000.0
            total_ms = (t4 - t0) * 1000.0
            rows.append((read_ms, holistic_ms, transform_ms, preview_ms,
                         total_ms))
            print(f"{count:5d} | {read_ms:7.1f} | {holistic_ms:12.1f} | "
                  f"{transform_ms:13.2f} | {preview_ms:10.1f} | "
                  f"{total_ms:8.1f} | {1000.0 / total_ms:5.1f}")
            count += 1
            if key in (27, ord("q")):
                break
    finally:
        landmarks.close()
        cap.release()
        cv2.destroyAllWindows()

    if not rows:
        print("No frames measured.")
        return
    a = np.asarray(rows)
    avg = a.mean(axis=0)
    print("-" * 88)
    print(f"AVERAGE read {avg[0]:.1f} ms | holistic {avg[1]:.1f} ms | "
          f"transforms {avg[2]:.2f} ms | preview {avg[3]:.1f} ms | "
          f"total {avg[4]:.1f} ms")
    print(f"Measured live rate: {1000.0 / avg[4]:.2f} fps over {len(rows)} frames")


if __name__ == "__main__":
    profile_capture()
