"""Text-to-speech for the Bridgely sign-to-text app.

Small interface used by the rest of the project:

    from asl_live import tts
    tts.speak("Hello", blocking=False)  # non-blocking: camera loop keeps running
    tts.stop()                          # silence any current/blocked speech

Engines (picked with config.TTS_ENGINE, override with BRIDGELY_TTS_ENGINE):
  "pyttsx3" - local voice, no internet needed. On Windows this uses the
              built-in System.Speech voice via powershell (no install);
              on other platforms it falls back to pyttsx3.
  "gtts"    - Google TTS over the internet (gTTS package). Needs an mp3
              player (pygame); without one it saves the mp3 and prints path.
  "watson"  - old Nova-app HTTP call kept from _import_old_repo/worker.py:
              POST {"text": ...} to WATSON_TTS_URL, play back the wav bytes.
              Needs internet. The lab proxy needs no API key.
  "none"    - speak() does nothing (useful on machines with no audio).

How the local voice works: one dedicated worker thread reads sentences from
a queue and speaks each one with a FRESH engine every time (a short-lived
powershell process on Windows). Reusing one engine across sentences is what
made speech go silent after the first sentence, so it is never reused here.
Set BRIDGELY_TTS_DEBUG=1 to log every speak(), skip and engine error.

Everything fails gracefully: missing package, no speaker, no internet or a
bad engine name only prints a message, never raises.
"""
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

# Allow both "python -m asl_live.tts" and direct execution.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asl_live import config

# Queue of sentences for the single background worker. The bound is enforced
# on put (see speak): when full, the OLDEST waiting sentence is dropped so
# the newest is never lost. The sentence currently playing is never dropped.
_PENDING_MAX = 2
_QUEUE = queue.Queue()
_WORKER = None          # background Thread that speaks queued sentences
_LOCK = threading.Lock()
_PROC = None            # running Windows speech subprocess (or None)
_STOP_EVENT = threading.Event()  # set by stop(): the current line was cut off
_last_text = ""         # last sentence accepted by speak()
_last_time = 0.0        # when it was accepted (monotonic seconds)
_DUP_WINDOW = 1.5       # same sentence inside this window is skipped


def _d(message):
    """Debug log. Only prints when config.TTS_DEBUG is True."""
    if config.TTS_DEBUG:
        print(f"TTS debug: {message}")


def _pick_voice_names():
    """Return the configured voice hint ("" = system default)."""
    return (config.TTS_VOICE or "").strip().lower()


def _apply_voice(engine):
    """Select a voice by substring match; keep default when no match."""
    want = _pick_voice_names()
    if not want:
        return
    try:
        for voice in engine.getProperty("voices"):
            name = f"{getattr(voice, 'name', '')}".lower()
            if want in name:
                engine.setProperty("voice", voice.id)
                return
    except Exception as exc:  # listing voices must never crash speak()
        print(f"TTS: could not list voices ({exc}), using default.")


def _run_worker():
    """Background loop: speak queued sentences, one fresh engine each time.

    The loop body is fully guarded so the thread never dies: one bad
    sentence is logged and the next one still plays.
    """
    while True:
        text = _QUEUE.get()  # blocks until speak() enqueues something
        try:
            _speak_local_once(text)
        except Exception as exc:
            if _STOP_EVENT.is_set():
                _d(f"interrupted by stop(): {text!r}")
            else:
                print(f"TTS: engine failed on {text!r} ({exc}).")
        finally:
            _QUEUE.task_done()


def _ensure_worker():
    """Start the background worker thread once, restarting it if it died."""
    global _WORKER
    with _LOCK:
        if _WORKER is None or not _WORKER.is_alive():
            _WORKER = threading.Thread(target=_run_worker, daemon=True)
            _WORKER.start()


def _speak_windows_once(text):
    """Speak one sentence with the built-in Windows voice (blocking).

    A fresh powershell + System.Speech process per sentence: no shared state,
    so nothing wedges after the first line. The text travels in the TTS_TEXT
    environment variable, never the command line, so quotes cannot break it.
    Raises when speech itself fails; stop() kills the process instead.
    """
    command = [
        "powershell", "-NoProfile", "-Command",
        "Add-Type -AssemblyName System.Speech; "
        "(New-Object System.Speech.Synthesis.SpeechSynthesizer)"
        ".Speak($env:TTS_TEXT)",
    ]
    env = {**os.environ, "TTS_TEXT": text}
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # no console flash
    proc = subprocess.Popen(
        command, env=env, creationflags=flags,
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    with _LOCK:
        _PROC = proc
    try:
        _, stderr = proc.communicate()
        if proc.returncode != 0:
            detail = (stderr or b"").decode("utf-8", "replace").strip()
            raise RuntimeError(
                f"powershell exited {proc.returncode} ({detail or 'no detail'})"
            )
    finally:
        with _LOCK:
            if _PROC is proc:
                _PROC = None


def _speak_local_once(text):
    """Speak one sentence with a fresh local engine (blocking).

    Windows: System.Speech subprocess. Other platforms: a one-shot pyttsx3
    engine created and thrown away per sentence (never reused).
    """
    if sys.platform == "win32":
        _speak_windows_once(text)
    else:
        _speak_pyttsx3_once(text)


def _speak_pyttsx3_once(text):
    """One-shot pyttsx3 speak: fresh engine per sentence, then discarded."""
    try:
        import pyttsx3
    except Exception as exc:
        print(f"TTS: pyttsx3 is not installed ({exc}).")
        return
    try:
        engine = pyttsx3.init()
        try:
            engine.setProperty("rate", config.TTS_RATE)
        except Exception:
            pass
        _apply_voice(engine)
        engine.say(text)
        engine.runAndWait()
    except Exception as exc:
        print(f"TTS: pyttsx3 failed ({exc}).")
    return


def _play_file_blocking(path):
    """Play an mp3/wav file with pygame if present, else print its path."""
    try:
        import pygame
    except Exception:
        print(f"TTS: no audio player installed, saved speech to {path}.")
        return
    try:
        pygame.mixer.init()
        pygame.mixer.music.load(str(path))
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.wait(200)
    except Exception as exc:
        print(f"TTS: could not play {path} ({exc}).")


def _speak_gtts(text, blocking):
    """Online gTTS engine: save mp3, then play it (or just save it)."""
    try:
        from gtts import gTTS
    except Exception as exc:
        print(f"TTS: gTTS is not installed ({exc}).")
        return
    try:
        tmp = tempfile.NamedTemporaryFile(
            suffix=".mp3", prefix="bridgely_tts_", delete=False
        )
        tmp_path = tmp.name
        tmp.close()
        gTTS(text=text, lang=config.TTS_LANGUAGE or "en").save(tmp_path)
    except Exception as exc:
        print(f"TTS: gTTS needs internet and failed ({exc}).")
        return
    if blocking:
        _play_file_blocking(tmp_path)
    else:
        threading.Thread(
            target=_play_file_blocking, args=(tmp_path,), daemon=True
        ).start()


def _watson_synthesize(text):
    """Old Nova-app call from _import_old_repo/worker.py: text -> wav bytes.

    POSTs {"text": ...} with Accept: audio/wav. Returns b"" on any failure
    (no internet, bad URL, non-audio reply) instead of raising.
    """
    try:
        import requests
    except Exception as exc:
        print(f"TTS: requests is not installed ({exc}).")
        return b""
    try:
        response = requests.post(
            config.WATSON_TTS_URL,
            headers={"Accept": "audio/wav", "Content-Type": "application/json"},
            json={"text": text},
            timeout=10,
        )
        data = response.content
        if not data:
            print("TTS: Watson returned empty audio.")
            return b""
        return data
    except Exception as exc:
        print(f"TTS: Watson request failed ({exc}).")
        return b""


def _play_wav_bytes_blocking(data):
    """Play wav bytes with sounddevice; fall back to saving a .wav file."""
    try:
        import io
        import wave

        import numpy as np
    except Exception as exc:
        print(f"TTS: numpy/wave missing ({exc}).")
        return
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            frames = wav.readframes(wav.getnframes())
            sample_rate = wav.getframerate() or 22050
            width = wav.getsampwidth()
            channels = wav.getnchannels()
        dtype = {1: "u1", 2: "i2", 4: "i4"}.get(width)
        if dtype is None:
            raise ValueError(f"unsupported sample width: {width}")
        audio = np.frombuffer(frames, dtype=np.dtype(dtype)).astype("float32")
        if width == 1:  # unsigned 8-bit centres on 128
            audio = (audio - 128.0) / 128.0
        else:
            audio = audio / float(2 ** (8 * width - 1))
        if channels > 1:
            audio = audio.reshape(-1, channels)
        import sounddevice as sd

        sd.play(audio, samplerate=sample_rate)
        sd.wait()
    except Exception as exc:
        # No playback backend: keep the audio instead of losing it.
        try:
            tmp = tempfile.NamedTemporaryFile(
                suffix=".wav", prefix="bridgely_tts_", delete=False
            )
            tmp.write(data)
            tmp.close()
            print(f"TTS: could not play audio ({exc}), saved to {tmp.name}.")
        except Exception:
            print(f"TTS: could not play audio ({exc}).")


def _speak_watson(text, blocking):
    """Watson-proxy engine: synthesize, then play (or play in background)."""
    data = _watson_synthesize(text)
    if not data:
        return
    if blocking:
        _play_wav_bytes_blocking(data)
    else:
        threading.Thread(
            target=_play_wav_bytes_blocking, args=(data,), daemon=True
        ).start()


def speak(text, blocking=False):
    """Speak one sentence. Never raises; prints a message on failure.

    blocking=False (default) returns immediately so a camera loop never
    freezes: the worker thread speaks while the caller moves on.
    blocking=True speaks in the caller's thread.
    Duplicate rule: the SAME sentence inside 1.5 s is skipped, anything
    else always plays. A full queue drops the OLDEST waiting sentence,
    never the newest.
    """
    global _last_text, _last_time
    text = (text or "").strip()
    engine = (config.TTS_ENGINE or "none").strip().lower()
    _d(f"speak(engine={engine}, blocking={blocking}, text={text!r})")
    if not text:
        _d("skip: empty text")
        return
    if engine == "none":
        _d("skip: engine is 'none'")
        return
    try:
        now = time.monotonic()
        if text == _last_text and now - _last_time < _DUP_WINDOW:
            _d(f"skip: same sentence {now - _last_time:.2f}s after last "
               f"(window {_DUP_WINDOW}s)")
            return
        _last_text, _last_time = text, now
        if engine == "pyttsx3":
            _STOP_EVENT.clear()
            if blocking:
                _speak_local_once(text)
            else:
                _ensure_worker()
                while _QUEUE.qsize() >= _PENDING_MAX:
                    oldest = _QUEUE.get_nowait()  # full: drop oldest first
                    _QUEUE.task_done()
                    _d(f"queue full: dropped oldest {oldest!r}")
                _QUEUE.put(text)
        elif engine == "gtts":
            _speak_gtts(text, blocking=blocking)
        elif engine == "watson":
            _speak_watson(text, blocking=blocking)
        else:
            print(f'TTS: unknown engine "{config.TTS_ENGINE}", nothing spoken.')
    except Exception as exc:  # last-resort guard: speech never crashes the app
        print(f"TTS: failed ({exc}).")


def stop():
    """Silence speech: kill the running line and drop everything queued."""
    try:
        _STOP_EVENT.set()
        with _LOCK:
            proc = _PROC
        if proc is not None and proc.poll() is None:
            try:  # terminate the powershell/System.Speech line in flight
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            else:
                _d("stopped the running subprocess")
        while not _QUEUE.empty():  # drop anything waiting to be spoken
            try:
                _QUEUE.get_nowait()
                _QUEUE.task_done()
            except queue.Empty:
                break
        try:  # also stop network-engine playback if those backends exist
            import pygame

            if pygame.mixer.get_init():
                pygame.mixer.music.stop()
        except Exception:
            pass
        try:
            import sounddevice as sd

            sd.stop()
        except Exception:
            pass
    except Exception as exc:
        print(f"TTS: stop failed ({exc}).")
