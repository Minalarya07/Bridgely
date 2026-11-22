"""Paths and settings shared by the offline ASL pipeline.

The reference folder is read-only. Everything here only points at it.
Camera, recording and live-transform settings also live here, so the capture
and diagnosis code never hard-codes them.

live_settings.json is written by settings_summary.py. If it exists, its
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
# 640x480 + Holistic model_complexity=0 are the Sprint C speed settings.
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
TARGET_FPS = 30
HOLISTIC_MODEL_COMPLEXITY = 0

# Recording windows (seconds).
COUNTDOWN_SECONDS = 3
RECORD_SECONDS = 3.0
FACE_RATIO_SECONDS = 2.0
PROFILE_SECONDS = 5.0

# Live transform defaults. These five values can be learned from the clips.
# "Do not hard-code" means: read them from here (or pass them explicitly),
# never write the numbers into the loops.
MIRROR_X = False          # x -> 1 - x
SWAP_HANDS = False        # swap left-hand and right-hand landmark blocks
X_SCALE = 1.0             # x -> 0.5 + (x - 0.5) * X_SCALE
FRAME_STRIDE = 1          # keep every Nth frame
RESAMPLE = False          # interpolate onto a uniform RESAMPLE_FPS timeline
RESAMPLE_FPS = 30.0       # target rate for resampling (training clips ~30 fps)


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
if isinstance(_SAVED.get("RESAMPLE"), bool):
    RESAMPLE = _SAVED["RESAMPLE"]
try:
    _saved_scale = float(_SAVED.get("X_SCALE", X_SCALE))
    if math.isfinite(_saved_scale) and _saved_scale > 0:
        X_SCALE = _saved_scale
    _saved_stride = int(_SAVED.get("FRAME_STRIDE", FRAME_STRIDE))
    FRAME_STRIDE = max(1, _saved_stride)
except (TypeError, ValueError):
    pass


# ---------------------------------------------------------------------------
# Sprint D: live sign-to-text subtitle app (python -m asl_live.live_app)
# ---------------------------------------------------------------------------
# Only these words are shown on screen, even though the model knows 250.
DEMO_VOCAB = ("hello", "thankyou", "yes", "no", "water")

# A prediction is shown only when its probability reaches this value.
# Start at 0.35. Raise it if wrong words appear; lower it if correct signs
# are rejected. Live webcam top-1 is often only 0.3-0.6.
CONFIDENCE_THRESHOLD = 0.35

# ---------------------------------------------------------------------------
# Sprint F: live accuracy decision logic (Checkpoint 1)
# ---------------------------------------------------------------------------
# When True, the live decision uses only the DEMO_VOCAB probabilities,
# renormalised to sum to 1, instead of the raw 250-word distribution. This is
# why small-vocab signs stuck at ~0.3 raw can still be accepted: the
# renormalised share inside the demo vocab is much higher.
RESTRICT_TO_VOCAB = True

# A sign is accepted only if top1 - top2 >= this margin (same probability
# space as the decision: renormalised vocab probs when RESTRICT_TO_VOCAB is
# True, raw 250-word probs otherwise). Start at 0.15: raise it to reject
# unsure signs, lower it if correct signs are rejected as "unsure".
MARGIN_THRESHOLD = 0.15

# Per-word minimum confidence, falling back to CONFIDENCE_THRESHOLD for words
# not listed here. Keys are lowercase model labels. Example:
# PER_WORD_THRESHOLDS = {"thankyou": 0.50, "yes": 0.30}
PER_WORD_THRESHOLDS = {}

# ---------------------------------------------------------------------------
# Sprint F Checkpoint 2: few-shot calibration (python -m asl_live.calibrate)
# ---------------------------------------------------------------------------
# When True, the restricted vocab distribution is blended with how similar
# the full 250-word output is to your own per-word prototypes (mean output
# vectors saved by calibrate.py). Off until eval_vocab shows it helps.
USE_PROTOTYPES = False
# Blend weight: 0.0 = model only, 1.0 = prototypes only. Start at 0.5.
PROTOTYPE_WEIGHT = 0.5
# Mean per-word output vectors, one 250-float list per DEMO_VOCAB word.
PROTOTYPES_PATH = ASL_LIVE_DIR / "prototypes.json"

# Sign start/end detection. Movement is the mean 2-D landmark displacement
# of one hand between two processed frames, in normalised 0-1 units.
# Tune this first: raise it if still hands start signs, lower it if slow or
# small signs are missed.
SIGN_MOVEMENT_THRESHOLD = 0.015
# A sign ends after the hands have been absent or still for this long.
SIGN_STILL_SECONDS = 0.4
# Segments outside this duration are ignored (a tap, or a whole sentence).
SIGN_MIN_SECONDS = 0.25
SIGN_MAX_SECONDS = 3.0

# Do not append the same word twice inside this window (seconds).
DUPLICATE_WINDOW_SECONDS = 1.5
# Number of words kept in the on-screen history line.
HISTORY_WORDS = 8
# Frames used to compute the displayed live fps.
LIVE_FPS_WINDOW = 30


# ---------------------------------------------------------------------------
# Sprint E: rule-based grammar smoothing (python -m asl_live.test_smoothing)
# ---------------------------------------------------------------------------
# A gap this long between accepted words finalises the current sentence.
SENTENCE_PAUSE_SECONDS = 2.5

# Sign-word tuples -> natural English. Keys use the lowercase model labels
# (for example "thankyou", not "thank you"). The longest matching tuple wins,
# so multi-word phrases are safe to add.
PHRASES = {
    ("hello",): "Hello",
    ("thankyou",): "Thank you",
    ("yes",): "Yes",
    ("no",): "No",
    ("yes", "water"): "Yes, water please",
    # To add a phrase, add another tuple here. For example (this also needs
    # "help" added to DEMO_VOCAB above, because live_app filters predictions):
    # ("water", "help"): "I need water",
}
