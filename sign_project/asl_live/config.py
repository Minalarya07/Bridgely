"""Paths and settings shared by the offline ASL pipeline.

The reference folder is read-only. Everything here only points at it.
Camera, recording and live-transform settings also live here, so the capture
and diagnosis code never hard-codes them.

live_settings.json is written by settings_summary.py. If it exists, its four
transform options override the defaults below the next time Python imports
this module (i.e. when you restart a script).
"""
import json
import math
from pathlib import Path

ASL_LIVE_DIR = Path(__file__).resolve().parent
REFERENCE_DIR = ASL_LIVE_DIR / "reference"

# Trained 250-word model and its weight file.
WEIGHTS_PATH = REFERENCE_DIR / "Transformer.weights.h5"

# The provided sample pack (parquet files + samples.csv + label map).
SAMPLES_ZIP = REFERENCE_DIR / "samples" / "samples.zip"

# Output files written by the Sprint B tools.
CLIPS_DIR = ASL_LIVE_DIR / "clips"          # raw webcam clips: <word>_<n>.npy
DATASET_STATS_PATH = ASL_LIVE_DIR / "dataset_stats.json"
LIVE_MEASUREMENTS_PATH = ASL_LIVE_DIR / "live_measurements.json"
LIVE_SETTINGS_PATH = ASL_LIVE_DIR / "live_settings.json"

# Webcam. Frames are NOT mirrored before MediaPipe; only the preview is flipped.
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
TARGET_FPS = 30

# Recording windows (seconds).
COUNTDOWN_SECONDS = 3
RECORD_SECONDS = 3.0
FACE_RATIO_SECONDS = 2.0

# Live transform defaults. These four are the values that settings_summary.py
# can learn from the recorded clips. "Do not hard-code" means: read them from
# here (or pass them explicitly), never write the numbers into the loops.
MIRROR_X = False          # x -> 1 - x
SWAP_HANDS = False        # swap left-hand and right-hand landmark blocks
X_SCALE = 1.0             # x -> 0.5 + (x - 0.5) * X_SCALE
FRAME_STRIDE = 1          # keep every Nth frame


def _read_live_settings(path):
    """Return the saved winner as a dict, or {} if it is missing/unreadable."""
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


_SAVED = _read_live_settings(LIVE_SETTINGS_PATH)
if isinstance(_SAVED.get("MIRROR_X"), bool):
    MIRROR_X = _SAVED["MIRROR_X"]
if isinstance(_SAVED.get("SWAP_HANDS"), bool):
    SWAP_HANDS = _SAVED["SWAP_HANDS"]
try:
    _saved_scale = float(_SAVED.get("X_SCALE", X_SCALE))
    if math.isfinite(_saved_scale) and _saved_scale > 0:
        X_SCALE = _saved_scale
    _saved_stride = int(_SAVED.get("FRAME_STRIDE", FRAME_STRIDE))
    FRAME_STRIDE = max(1, _saved_stride)
except (TypeError, ValueError):
    pass
