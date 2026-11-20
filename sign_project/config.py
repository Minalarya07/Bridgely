"""Central settings shared by every script. Edit SIGNS to match YOUR vocabulary."""
from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"        # recorded landmark sequences: data/<sign>/<person>_<time>.npy
MODELS_DIR = ROOT / "models"    # trained models go here
CLIPS_DIR = ROOT / "clips"      # sign video clips for text-to-sign (Sprint 4)

# Use signs that look clearly different from each other, and that you can
# perform consistently. Folder-safe names only (no spaces).
SIGNS = [
    "hello", "thank_you", "yes", "no", "help",
    "water", "eat", "stop", "home", "name",
]

SEQ_LEN = 30              # every recording is resampled to this many frames
RECORD_SECONDS = 2.0      # length of each recording window
SAMPLES_PER_SIGN = 30     # target number of recordings per sign
