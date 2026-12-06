"""Settings for the Bridgely web API (api/server.py).

Paths point at the files live_app.py and the dashboard already use, so all
three front ends stay in sync. Only stdlib imports here.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # project root (has asl_live/)

STATE_FILE = ROOT / "asl_live" / "state.json"      # written by live_app.py
COMMAND_FILE = ROOT / "asl_live" / "command.json"  # read by live_app.py
RESULTS_FILE = ROOT / "dashboard" / "results.json"  # filled in by you
PYTHON_311 = ROOT / "venv311" / "Scripts" / "python.exe"  # runs live_app.py

# Snapshot older than this counts as "not running" (same 3 s as dashboard).
STALE_SECONDS = 3.0


def _cors_origins():
    """Origins allowed to call the API. Override with comma-separated
    BRIDGELY_CORS_ORIGINS, e.g. "http://localhost:3000,https://mysite"."""
    raw = os.getenv("BRIDGELY_CORS_ORIGINS", "")
    if raw.strip():
        return [part.strip() for part in raw.split(",") if part.strip()]
    return [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]


CORS_ORIGINS = _cors_origins()
