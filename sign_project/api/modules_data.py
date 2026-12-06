"""Single source for the Bridgely module status list.

GET /api/modules serves get_modules(). dashboard/app.py keeps its own copy
of the same rows (it cannot import from api/ without the dashboard editing
rule changing); if you change a status here, mirror it there.
Only stdlib + asl_live.config imports (config never pulls in
tensorflow/mediapipe, so this stays light enough for the API).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # project root (has asl_live/)
sys.path.insert(0, str(ROOT))
from asl_live import config  # noqa: E402  (stdlib-only module, safe to import)


def get_modules():
    """Return the module rows. Statuses: working / in progress / pending /
    planned. Nothing is faked: unfinished work says so."""
    tts_working = bool(config.SPEAK_SENTENCES) and (
        str(config.TTS_ENGINE).lower() != "none")
    return [
        {"module": "Sign to Text", "status": "working",
         "note": "live webcam -> 250-word model -> subtitles."},
        {"module": "Grammar smoothing", "status": "working",
         "note": "rule-based phrases, no network."},
        {"module": "Text to Speech",
         "status": "working" if tts_working else "in progress",
         "note": f"engine={config.TTS_ENGINE}, speaks finalised sentences."},
        {"module": "Speech to Text", "status": "in progress",
         "note": "stt.py listens; live-app muting hook still to come."},
        {"module": "Text to Sign", "status": "pending",
         "note": "friend's module, integration planned."},
        {"module": "Eye-tracking keyboard", "status": "planned",
         "note": "out of scope for now (see AGENTS.md)."},
    ]
