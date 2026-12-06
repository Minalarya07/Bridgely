"""Bridgely web API: lets a separate frontend control and read live_app.py.

Run from the project root (separate venv, never venv311):

    .\\venv_dash\\Scripts\\uvicorn api.server:app --port 8000

Design notes (viva-simple):
- The API never imports tensorflow/mediapipe and never touches the model.
  It only reads asl_live/state.json, writes asl_live/command.json, and
  starts/stops live_app.py as a subprocess -- the same files the Streamlit
  dashboard uses, so both front ends agree.
- Every endpoint returns JSON and never crashes on missing files: a missing
  or half-written state.json just reports "running": false.
"""
import json
import subprocess
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from api import settings
from api.modules_data import get_modules

app = FastAPI(title="Bridgely API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,  # frontend dev servers
    allow_methods=["*"],
    allow_headers=["*"],
)

_PROC = None            # live_app.py subprocess handle (None when stopped)
_LOCK = threading.Lock()  # guards _PROC so Start/Stop cannot race


class VoiceOrder(BaseModel):
    """POST /api/voice body: {"on": true} speaks, {"on": false} mutes."""
    on: bool


def _read_json(path):
    """Parsed JSON, or None when missing, half-written or wrong-shaped."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _proc_running():
    """True while our live_app.py subprocess is still alive."""
    return _PROC is not None and _PROC.poll() is None


@app.get("/health")
@app.get("/api/health")
def health():
    """Liveness probe for the frontend."""
    return {"ok": True}


@app.get("/")
def root():
    """Landing page so opening the base URL is not a bare 404."""
    return {
        "ok": True,
        "service": "Bridgely sign-to-text API",
        "docs": "/docs",
        "endpoints": [
            "/api/health",
            "/api/state",
            "/api/voice",
            "/api/start",
            "/api/stop",
            "/api/results",
            "/api/modules",
        ],
    }


@app.get("/api/state")
def state():
    """Snapshot from live_app.py plus "running" (fresh within 3 s)."""
    data = _read_json(settings.STATE_FILE)
    if data is None:
        return {"running": False,
                "error": "state.json unavailable (live app not running?)"}
    try:
        running = (time.time() - float(data.get("updated_at", 0))
                   <= settings.STALE_SECONDS)
    except (TypeError, ValueError):
        running = False
    return {**data, "running": running}


@app.post("/api/voice")
def voice(order: VoiceOrder):
    """Voice on/off: writes command.json exactly like dashboard/app.py."""
    try:
        settings.COMMAND_FILE.write_text(json.dumps({"voice": order.on}),
                                         encoding="utf-8")
    except OSError as exc:
        raise HTTPException(status_code=500,
                            detail=f"cannot write command.json ({exc})")
    return {"ok": True, "voice": order.on}


@app.post("/api/start")
def start():
    """Start live_app.py once (a second call reports already running)."""
    global _PROC
    with _LOCK:
        if _proc_running():
            return {"started": False, "reason": "already running"}
        if not settings.PYTHON_311.exists():
            raise HTTPException(status_code=500, detail=(
                f"project python not found: {settings.PYTHON_311}"))
        try:
            _PROC = subprocess.Popen(
                [str(settings.PYTHON_311), "-m", "asl_live.live_app"],
                cwd=str(settings.ROOT),
            )
        except Exception as exc:
            raise HTTPException(status_code=500,
                                detail=f"could not start live_app ({exc})")
        return {"started": True}


@app.post("/api/stop")
def stop():
    """Stop the live_app.py process started here (no-op when idle)."""
    global _PROC
    with _LOCK:
        proc, _PROC = _PROC, None
    if proc is None or proc.poll() is not None:
        return {"stopped": False, "reason": "not running"}
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    return {"stopped": True}


@app.get("/api/results")
def results():
    """Contents of dashboard/results.json (you fill in the per-word TODOs)."""
    data = _read_json(settings.RESULTS_FILE)
    if data is None:
        return {"error": "dashboard/results.json not found"}
    return data


@app.get("/api/modules")
def modules():
    """Module status list (single source: api/modules_data.py)."""
    return {"modules": get_modules()}
