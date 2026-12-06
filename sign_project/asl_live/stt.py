"""Speech-to-text for the Bridgely sign-to-text app.

Small interface used by the rest of the project:

    from asl_live import stt
    text = stt.listen_once(timeout=5.0)   # "" when nothing heard / no mic
    stt.start_stream(print)               # calls print(text) in the background
    stt.stop_stream()

Engines (picked with config.STT_ENGINE, override with BRIDGELY_STT_ENGINE):
  "speech_recognition" - laptop mic + Google recogniser (SpeechRecognition
                         package). Needs internet + a microphone.
  "watson"             - laptop mic + the old Nova-app Watson proxy call kept
                         from _import_old_repo/worker.py. Needs internet.
  "none"               - listen_once() always returns "" (no mic machines).

Everything fails gracefully: no microphone, no internet, missing package or
a bad engine name returns "" (or just prints a message for the stream),
never raises.
"""
import sys
import threading
from pathlib import Path

# Allow both "python -m asl_live.stt" and direct execution.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asl_live import config

_STREAM_THREAD = None       # background Thread running start_stream()'s loop
_STOP_EVENT = threading.Event()  # tells the stream loop to exit


def _capture_audio(timeout):
    """Record one phrase from the microphone. Returns AudioData or None.

    Needs the SpeechRecognition package and a working microphone (PyAudio).
    Any problem (missing package, no mic, silence) prints a short message
    and returns None instead of raising.
    """
    if timeout is None:
        timeout = config.STT_TIMEOUT
    try:
        import speech_recognition as sr
    except Exception:
        print("STT: SpeechRecognition is not installed (pip install it).")
        return None
    try:
        recognizer = sr.Recognizer()
        try:
            microphone = sr.Microphone()
        except Exception as exc:
            print(f"STT: no microphone ({exc}).")
            return None
        with microphone as source:
            try:  # brief calibration so quiet rooms still trigger
                recognizer.adjust_for_ambient_noise(source, duration=0.2)
            except Exception:
                pass
            try:
                return recognizer.listen(
                    source, timeout=timeout, phrase_time_limit=timeout
                )
            except Exception:
                return None  # timeout with no speech: normal, stay silent
    except Exception as exc:
        print(f"STT: microphone capture failed ({exc}).")
        return None


def _listen_google(timeout):
    """Mic + Google recogniser (the default engine)."""
    audio = _capture_audio(timeout)
    if audio is None:
        return ""
    try:
        import speech_recognition as sr

        recognizer = sr.Recognizer()
        return recognizer.recognize_google(
            audio, language=config.STT_LANGUAGE or "en-US"
        ).strip()
    except Exception as exc:
        # UnknownValueError (unintelligible) and RequestError (no internet)
        # both land here: stay silent instead of crashing the caller.
        message = str(exc).strip()
        if message:
            print(f"STT: could not transcribe ({message}).")
        return ""


def _watson_transcribe(wav_bytes):
    """Old Nova-app call from _import_old_repo/worker.py: wav bytes -> text.

    POSTs raw audio to WATSON_STT_URL and reads
    results[0].alternatives[0].transcript. Returns "" on any failure.
    """
    try:
        import requests
    except Exception as exc:
        print(f"STT: requests is not installed ({exc}).")
        return ""
    try:
        response = requests.post(
            config.WATSON_STT_URL,
            params={"model": config.WATSON_STT_MODEL},
            data=wav_bytes,
            timeout=10,
        )
        result = response.json()
        if result.get("results"):
            return result["results"][0]["alternatives"][0]["transcript"].strip()
        return ""
    except Exception as exc:
        print(f"STT: Watson request failed ({exc}).")
        return ""


def _listen_watson(timeout):
    """Mic + Watson proxy (keeps the old URL/params/parsing, adds the mic)."""
    audio = _capture_audio(timeout)
    if audio is None:
        return ""
    try:
        wav_bytes = audio.get_wav_data()
    except Exception as exc:
        print(f"STT: could not encode audio ({exc}).")
        return ""
    return _watson_transcribe(wav_bytes)


def listen_once(timeout=None):
    """Listen once and return the heard text, or "" when nothing usable.

    Never raises: no mic, no internet, silence and unknown engines all give
    "" (with at most a one-line message).
    """
    if timeout is None:
        timeout = config.STT_TIMEOUT
    try:
        engine = (config.STT_ENGINE or "none").strip().lower()
        if engine == "none":
            return ""
        if engine == "watson":
            return _listen_watson(timeout)
        if engine in ("speech_recognition", "google", "default"):
            return _listen_google(timeout)
        print(f'STT: unknown engine "{config.STT_ENGINE}", returning "".')
        return ""
    except Exception as exc:  # last-resort guard: listening never crashes
        print(f"STT: failed ({exc}).")
        return ""


def _stream_loop(callback):
    """Background loop: listen repeatedly, call callback(text) when heard."""
    while not _STOP_EVENT.is_set():
        text = listen_once()
        if text and not _STOP_EVENT.is_set():
            try:
                callback(text)
            except Exception as exc:
                print(f"STT: stream callback failed ({exc}).")


def start_stream(callback):
    """Call callback(text) in the background for every heard phrase."""
    global _STREAM_THREAD
    stop_stream()  # restart cleanly if called twice
    _STOP_EVENT.clear()
    _STREAM_THREAD = threading.Thread(
        target=_stream_loop, args=(callback,), daemon=True
    )
    _STREAM_THREAD.start()


def stop_stream():
    """Stop a stream started with start_stream() (does nothing if idle)."""
    global _STREAM_THREAD
    _STOP_EVENT.set()
    thread, _STREAM_THREAD = _STREAM_THREAD, None
    if thread is not None and thread.is_alive():
        thread.join(timeout=1.0)
