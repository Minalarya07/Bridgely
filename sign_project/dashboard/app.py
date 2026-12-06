"""Bridgely review dashboard (Streamlit).

Run from the project root in its own venv (see README "Review dashboard"):

    .\\venv_dash\\Scripts\\streamlit run dashboard/app.py

Pages (sidebar): Live, Results, Modules. Live reads asl_live/state.json,
which live_app.py rewrites up to 5 times a second; anything older than 3 s
means the live app is not running. No fake data: missing pieces say
"in progress".
"""
import html
import json
import subprocess
import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]  # project root (has asl_live/)
sys.path.insert(0, str(ROOT))
from asl_live import config  # noqa: E402  (for the TTS module badge)

STATE_FILE = ROOT / "asl_live" / "state.json"
COMMAND_FILE = ROOT / "asl_live" / "command.json"
RESULTS_FILE = Path(__file__).resolve().parent / "results.json"
EVAL_REPORT = ROOT / "asl_live" / "eval_report.json"
PYTHON_311 = ROOT / "venv311" / "Scripts" / "python.exe"
STALE_SECONDS = 3.0  # state.json older than this = "not running"

st.set_page_config(page_title="Bridgely dashboard", layout="wide")


def read_json(path):
    """Return parsed JSON, or None when missing/unreadable (never raises)."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def is_fresh(state):
    """True when the snapshot exists and was written within STALE_SECONDS."""
    if not isinstance(state, dict):
        return False
    try:
        return (time.time() - float(state.get("updated_at", 0))) <= STALE_SECONDS
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Live page
# ---------------------------------------------------------------------------
def start_live_app():
    """Launch live_app.py in the project venv; keep the handle for Stop."""
    proc = st.session_state.get("live_proc")
    if proc is not None and proc.poll() is None:
        st.info("Live app is already running.")
        return
    if not PYTHON_311.exists():
        st.error(f"Python not found: {PYTHON_311}")
        return
    try:
        st.session_state["live_proc"] = subprocess.Popen(
            [str(PYTHON_311), "-m", "asl_live.live_app"], cwd=str(ROOT)
        )
        st.success("Live app started (a camera window should appear).")
    except Exception as exc:
        st.error(f"Could not start the live app ({exc}).")


def stop_live_app():
    """Terminate the handle kept by Start (no-op when nothing runs)."""
    proc = st.session_state.pop("live_proc", None)
    if proc is None or proc.poll() is not None:
        st.info("Live app is not running.")
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    st.success("Live app stopped.")


def set_voice(on):
    """Write the command file that live_app.py polls once a second."""
    try:
        COMMAND_FILE.write_text(json.dumps({"voice": bool(on)}),
                                encoding="utf-8")
        st.success(f"Voice {'on' if on else 'off'} (applies within ~1 s).")
    except Exception as exc:
        st.error(f"Could not write command.json ({exc}).")


def show_live():
    """Big subtitle, current word, top-3 chart, status, history, controls."""
    st.title("Live sign-to-text")
    state = read_json(STATE_FILE) if STATE_FILE.exists() else None

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        if st.button("Start live app"):
            start_live_app()
    with col_b:
        if st.button("Stop"):
            stop_live_app()
    with col_c:
        voice = st.columns(2)
        with voice[0]:
            if st.button("Voice on"):
                set_voice(True)
        with voice[1]:
            if st.button("Voice off"):
                set_voice(False)

    if not is_fresh(state):
        st.warning("Live app not running (state.json is missing or older "
                   "than 3 s). Press Start live app.")
        return

    sentence = html.escape(str(state.get("sentence") or ""))
    st.markdown(
        f"<div style='font-size:44px; font-weight:700; line-height:1.2;"
        f" padding:12px 0;'>{sentence or '&nbsp;'}</div>",
        unsafe_allow_html=True,
    )

    word = state.get("latest_word") or "-"
    conf = state.get("latest_confidence", 0.0)
    fps = state.get("fps", 0.0)
    status = state.get("status", "-")
    voice_on = state.get("voice_on")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Current word", word)
    m2.metric("Confidence", f"{conf:.2f}" if isinstance(conf, (int, float))
              else str(conf))
    m3.metric("FPS", f"{fps:.1f}" if isinstance(fps, (int, float)) else fps)
    m4.metric("Status", f"{status} | voice "
              f"{'on' if voice_on else 'off' if voice_on is not None else '-'}")

    top3 = state.get("top3") or []
    if top3:
        st.subheader("Top-3")
        st.bar_chart({str(w): float(p) for w, p in top3})

    history = state.get("history") or []
    st.subheader("Sentence history")
    if history:
        for line in reversed(history):
            st.write("- " + str(line))
    else:
        st.write("in progress - no finished sentences yet.")

    st.subheader("Raw word stream")
    raw = state.get("raw_words") or []
    st.write(" ".join(str(w) for w in raw) if raw else "in progress - "
             "no accepted words yet.")


# ---------------------------------------------------------------------------
# Results page
# ---------------------------------------------------------------------------
def show_results():
    """Headline numbers, before/after table, per-word table, eval report."""
    st.title("Results")
    results = read_json(RESULTS_FILE)
    if not results:
        st.warning("in progress - dashboard/results.json is missing.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Top-1 (unrestricted)", results.get("unrestricted_top1",
                                                     "in progress"))
        c2.metric("Top-1 (restricted)", results.get("restricted_top1",
                                                   "in progress"))
        c3.metric("FPS before", results.get("fps_before", "in progress"))
        c4.metric("FPS after", results.get("fps_after", "in progress"))

        st.subheader("Before / after")
        st.table([
            {"Setup": "Unrestricted 250-word top-1",
             "Value": results.get("unrestricted_top1", "in progress")},
            {"Setup": "Restricted vocab top-1",
             "Value": results.get("restricted_top1", "in progress")},
            {"Setup": "FPS before (full frame / complex model)",
             "Value": results.get("fps_before", "in progress")},
            {"Setup": "FPS after (640x480 / model_complexity=0)",
             "Value": results.get("fps_after", "in progress")},
        ])

        st.subheader("Per word")
        per_word = results.get("per_word")
        if per_word:
            st.table(per_word)
            st.caption("Rows marked TODO live in dashboard/results.json - "
                       "fill them in after eval_vocab.")
        else:
            st.write("in progress - no per-word rows yet.")

    st.subheader("Latest eval_vocab report")
    report = read_json(EVAL_REPORT)
    if report is None:
        st.write("in progress - asl_live/eval_report.json not found yet.")
    else:
        st.json(report)


# ---------------------------------------------------------------------------
# Modules page
# ---------------------------------------------------------------------------
def show_modules():
    """Module table with honest status badges (no fake data)."""
    st.title("Modules")
    tts_working = bool(config.SPEAK_SENTENCES) and (
        str(config.TTS_ENGINE).lower() != "none")
    st.table([
        {"Module": "Sign to Text", "Status": "working",
         "Note": "live webcam -> 250-word model -> subtitles."},
        {"Module": "Grammar smoothing", "Status": "working",
         "Note": "rule-based phrases, no network."},
        {"Module": "Text to Speech",
         "Status": "working" if tts_working else "in progress",
         "Note": f"engine={config.TTS_ENGINE}, speaks finalised sentences."},
        {"Module": "Speech to Text", "Status": "in progress",
         "Note": "stt.py listens; live-app muting hook still to come."},
        {"Module": "Text to Sign", "Status": "pending",
         "Note": "friend's module, integration planned."},
        {"Module": "Eye-tracking keyboard", "Status": "planned",
         "Note": "out of scope for now (see AGENTS.md)."},
    ])


page = st.sidebar.radio("Page", ["Live", "Results", "Modules"])
if page == "Live":
    show_live()
    if st.checkbox("Auto-refresh", value=True):
        time.sleep(0.5)
        st.rerun()
elif page == "Results":
    show_results()
else:
    show_modules()
