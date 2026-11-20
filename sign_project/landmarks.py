"""MediaPipe Holistic -> one fixed-size feature vector per frame.

IMPORTANT: data collection (collect_data.py) and live recognition (Sprint 3)
must both use this exact file, otherwise the model sees different features
at training time and at run time.

Feature layout (273 numbers per frame):
  21  upper-body pose points (nose, shoulders, elbows, wrists) x3, relative to
      shoulder centre and scaled by shoulder width
  63  left hand x3, relative to shoulder centre   (zeros if not visible)
  63  left hand x3, relative to its own wrist     (hand SHAPE, zeros if missing)
  63  right hand relative to shoulder centre
  63  right hand relative to its own wrist

Frames are NOT mirrored before processing, so MediaPipe's left/right labels
stay consistent. Only the on-screen preview is flipped.
"""
import cv2
import mediapipe as mp
import numpy as np

POSE_IDX = [0, 11, 12, 13, 14, 15, 16]  # nose, shoulders, elbows, wrists
FEATURE_DIM = len(POSE_IDX) * 3 + 4 * 21 * 3  # 21 + 252 = 273

_mp_holistic = mp.solutions.holistic
_mp_draw = mp.solutions.drawing_utils


class LandmarkExtractor:
    def __init__(self, model_complexity: int = 1):
        # model_complexity=0 is faster if your laptop struggles
        self.holistic = _mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=model_complexity,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def process(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        return self.holistic.process(rgb)

    @staticmethod
    def _to_array(landmark_list, n):
        return np.array(
            [[l.x, l.y, l.z] for l in landmark_list.landmark[:n]], dtype=np.float32
        )

    def features(self, results):
        """Return (feature_vector[273], any_hand_visible: bool)."""
        zeros = np.zeros(FEATURE_DIM, dtype=np.float32)
        if results.pose_landmarks is None:
            return zeros, False

        pose = self._to_array(results.pose_landmarks, 33)
        center = (pose[11] + pose[12]) / 2.0
        scale = float(np.linalg.norm(pose[11, :2] - pose[12, :2]))
        if scale < 1e-3:
            return zeros, False

        parts = [((pose[POSE_IDX] - center) / scale).ravel()]
        hand_seen = False
        for hand_lms in (results.left_hand_landmarks, results.right_hand_landmarks):
            if hand_lms is None:
                parts.append(np.zeros(63, dtype=np.float32))
                parts.append(np.zeros(63, dtype=np.float32))
            else:
                hand_seen = True
                h = self._to_array(hand_lms, 21)
                parts.append(((h - center) / scale).ravel())
                parts.append(((h - h[0]) / scale).ravel())
        return np.concatenate(parts).astype(np.float32), hand_seen

    @staticmethod
    def draw(frame_bgr, results):
        """Draw skeleton onto the frame (in place)."""
        _mp_draw.draw_landmarks(frame_bgr, results.pose_landmarks, _mp_holistic.POSE_CONNECTIONS)
        _mp_draw.draw_landmarks(frame_bgr, results.left_hand_landmarks, _mp_holistic.HAND_CONNECTIONS)
        _mp_draw.draw_landmarks(frame_bgr, results.right_hand_landmarks, _mp_holistic.HAND_CONNECTIONS)
