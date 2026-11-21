"""Paths and settings shared by the offline ASL pipeline.

The reference folder is read-only. Everything here only points at it.
Camera/frame-rate settings for the later webcam stage belong here too, so they
are not hard-coded in the capture loop.
"""
from pathlib import Path

ASL_LIVE_DIR = Path(__file__).resolve().parent
REFERENCE_DIR = ASL_LIVE_DIR / "reference"

# Trained 250-word model and its weight file.
WEIGHTS_PATH = REFERENCE_DIR / "Transformer.weights.h5"

# The provided sample pack (parquet files + samples.csv + label map).
SAMPLES_ZIP = REFERENCE_DIR / "samples" / "samples.zip"

# Future webcam stage: keep these configurable instead of hard-coding them.
CAMERA_INDEX = 0
TARGET_FPS = 30
