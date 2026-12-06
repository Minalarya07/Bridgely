"""Manual speech check: speak five sentences, then listen once.

No camera or model is used. Usage (from the project root):

    .\\venv311\\Scripts\\python.exe -m asl_live.test_speech

It speaks five sentences 3 s apart with non-blocking TTS (the same path
the live app uses), so you can check all five are heard. Then it listens
once with STT and prints what it heard. Missing mic/internet/packages only
print messages; the script never crashes with a traceback.
"""
import sys
import time
from pathlib import Path

# Allow both "python -m asl_live.test_speech" and direct execution.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asl_live import config, stt, tts

# Five short, distinct lines, each well under the 3 s gap so every one plays.
TEST_SENTENCES = [
    "One. Testing the voice.",
    "Two. The camera keeps running.",
    "Three. Every sentence gets a fresh voice.",
    "Four. Nothing is skipped.",
    "Five. Speech test complete.",
]
GAP_SECONDS = 3.0


def main():
    print(f"TTS engine: {config.TTS_ENGINE} (voice={config.TTS_VOICE!r}, "
          f"rate={config.TTS_RATE}, debug={config.TTS_DEBUG})")
    print(f"STT engine: {config.STT_ENGINE} (language={config.STT_LANGUAGE}, "
          f"timeout={config.STT_TIMEOUT})")
    for i, line in enumerate(TEST_SENTENCES, start=1):
        print(f"Speaking {i}/5: {line}")
        tts.speak(line)  # non-blocking, like live_app: 3 s gap lets each finish
        time.sleep(GAP_SECONDS)
    print("Listening... please speak now.")
    heard = stt.listen_once(timeout=config.STT_TIMEOUT)
    if heard:
        print(f"Heard: {heard}")
    else:
        print('Heard nothing (silence, no mic, or no internet). Got: ""')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
