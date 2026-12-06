"""Sprint D/E: live sign-to-text subtitles from the webcam.

Nothing is trained here. The loop:
  1. reads webcam frames (the preview is mirrored, MediaPipe gets the raw frame),
  2. runs Holistic on every frame and keeps a rolling buffer of landmarks,
  3. starts a sign when a hand is visible and moving, ends it after the hands
     are absent or still for SIGN_STILL_SECONDS,
  4. applies the saved live settings (mirror, swap, stride, scale, resample)
     and runs predict_sequence() on the finished segment,
  5. shows the word only if it is in DEMO_VOCAB and reaches
     CONFIDENCE_THRESHOLD,
  6. builds a sentence from the accepted words and smooths it with
     asl_live/smoothing.py (rule-based, no LLM or network).

Keys: Q quit, C clear the sentence/history, D toggle the debug top-3 overlay,
V toggle the voice that speaks each finalised sentence.

Usage (from the project root):
    .\\venv311\\Scripts\\python.exe -m asl_live.live_app
"""
import os
import sys
import time
import json
from collections import deque
from pathlib import Path

# Keep TensorFlow's C++ log noise down before TensorFlow is imported.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Allow both "python -m asl_live.live_app" and direct execution.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from asl_live import config
from asl_live.capture import (
    LEFT_HAND,
    RIGHT_HAND,
    WebcamLandmarks,
    apply_live_transforms,
    draw_centered_text,
    draw_landmarks,
    draw_text,
    open_camera,
)
from asl_live.labels import WORD_TO_INDEX
from asl_live.predict import predict_sequence, top_k
from asl_live.smoothing import smooth
from asl_live import tts

WINDOW = "ASL live subtitles (preview mirrored)"
ESC = 27


# ---------------------------------------------------------------------------
# Sprint F: decision logic (shared with eval_vocab.py, which mirrors it)
# ---------------------------------------------------------------------------
def _vocab_words():
    """DEMO_VOCAB entries that exist in the 250-word label map, in order."""
    return [w for w in config.DEMO_VOCAB if w in WORD_TO_INDEX]


def _blended(probs, words, sub):
    """Blend the restricted distribution with prototypes when enabled.

    Imported lazily so the webcam loop starts even if calibrate.py ever
    grows heavier imports; calibrate.py itself never imports live_app.
    """
    if not config.USE_PROTOTYPES:
        return sub
    from asl_live.calibrate import blend_with_prototypes
    return blend_with_prototypes(probs, words, sub)


def decide_word(probs):
    """Decide one word from a 250-word probability vector.

    When RESTRICT_TO_VOCAB is True, only the DEMO_VOCAB entries are kept and
    renormalised to sum to 1; when USE_PROTOTYPES is also True that
    distribution is blended with the cosine similarity to your calibrated
    prototypes (see calibrate.py). The returned top-3 and margin live in the
    final decision space. Otherwise the raw 250-word distribution is used.

    Returns (word, prob, margin, threshold, accepted, top3) where top3 is the
    list shown in the debug overlay, margin is top1 - top2, threshold is the
    per-word (or fallback) confidence cut-off, and accepted is True only if
    the word passes the confidence cut-off, the margin cut-off (and, when
    unrestricted, membership in DEMO_VOCAB).
    """
    top3_full = top_k(np.asarray(probs, dtype=np.float64), k=3)
    if config.RESTRICT_TO_VOCAB:
        words = _vocab_words()
        idx = [WORD_TO_INDEX[w] for w in words]
        sub = np.asarray(probs, dtype=np.float64)[idx]
        total = float(sub.sum())
        # Softmax outputs are strictly positive, so total > 0 in practice.
        if total > 0:
            sub = sub / total
        sub = _blended(probs, words, sub)
        order = np.argsort(sub)[::-1]
        top3 = [(words[i], float(sub[i])) for i in order[:3]]
        word, prob = top3[0]
        margin = float(sub[order[0]] - sub[order[1]]) if len(order) >= 2 else prob
    else:
        top3 = [(w, float(p)) for w, p in top3_full]
        word, prob = top3[0]
        margin = float(top3[0][1] - top3[1][1]) if len(top3) >= 2 else prob

    threshold = float(
        config.PER_WORD_THRESHOLDS.get(word, config.CONFIDENCE_THRESHOLD)
    )
    accepted = prob >= threshold and margin >= config.MARGIN_THRESHOLD
    if not config.RESTRICT_TO_VOCAB and word not in config.DEMO_VOCAB:
        accepted = False
    return word, prob, margin, threshold, accepted, top3


# ---------------------------------------------------------------------------
# Motion detection helpers
# ---------------------------------------------------------------------------
def hand_movement(prev_raw, raw):
    """Mean 2-D movement of one hand between two frames (normalised units).

    Each hand block is checked separately and the largest value is returned,
    so one moving hand is enough to start a sign. Landmarks that are missing
    in either frame are skipped, and two absent hands give 0.0.
    """
    movements = []
    for block in (LEFT_HAND, RIGHT_HAND):
        before = prev_raw[block, :2]
        after = raw[block, :2]
        both = np.isfinite(before).all(axis=1) & np.isfinite(after).all(axis=1)
        if both.any():
            step = np.linalg.norm(after[both] - before[both], axis=1)
            movements.append(float(step.mean()))
    return max(movements) if movements else 0.0


class SignSegmenter:
    """Collect frames into sign segments using hand motion.

    update() is called once per processed frame. It returns (raw, timestamps)
    when a valid sign just ended, otherwise None. The rolling buffer keeps the
    frames needed to rebuild the segment, with their capture times.
    """

    def __init__(self):
        self.frames = deque()      # (timestamp, raw, moving)
        self.signing = False
        self.start = 0.0
        self.last_active = 0.0
        self.blocked = False       # a too-long sign is ignored until a pause
        self.prev_raw = None
        self.prev_t = None

    def update(self, now, raw):
        moving = False
        if self.prev_raw is not None:
            moving = hand_movement(self.prev_raw, raw) >= config.SIGN_MOVEMENT_THRESHOLD

        self.frames.append((now, raw, moving))
        # Only keep what a single maximum-length segment can need.
        keep_after = now - (config.SIGN_MAX_SECONDS + config.SIGN_STILL_SECONDS + 1.0)
        while self.frames and self.frames[0][0] < keep_after:
            self.frames.popleft()

        segment = None
        if moving:
            if not self.signing and not self.blocked:
                # Start one frame early: movement needs two frames to show up.
                self.signing = True
                self.start = self.prev_t if self.prev_t is not None else now
                self.last_active = now
            elif self.signing:
                self.last_active = now
                if now - self.start > config.SIGN_MAX_SECONDS:
                    # Too long to be one isolated word: drop it and wait for a
                    # real pause before starting again.
                    self.signing = False
                    self.blocked = True
        else:
            # Hands absent or still. A pause also clears the too-long block.
            self.blocked = False
            if self.signing and now - self.last_active >= config.SIGN_STILL_SECONDS:
                segment = self._take_segment()
                self.signing = False

        self.prev_raw = raw
        self.prev_t = now
        return segment

    def _take_segment(self):
        """Build (raw, timestamps) from start to the last moving frame."""
        selected = [
            (t, raw) for t, raw, _ in self.frames
            if self.start - 1e-9 <= t <= self.last_active + 1e-9
        ]
        if len(selected) < 2:
            return None

        times = np.asarray([t for t, _ in selected], dtype=np.float64)
        duration = float(times[-1] - times[0])
        if not (config.SIGN_MIN_SECONDS <= duration <= config.SIGN_MAX_SECONDS):
            return None

        raw = np.stack([frame for _, frame in selected]).astype(np.float32)
        return raw, times


# ---------------------------------------------------------------------------
# Drawing helpers (display only)
# ---------------------------------------------------------------------------
def _centered_text(frame, text, y, scale, color, thickness=2):
    """Draw centred text with a black outline, shrinking it to fit the width."""
    height, width = frame.shape[:2]
    while scale > 0.4:
        (tw, _), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
        )
        if tw <= width - 40:
            break
        scale -= 0.05
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x = max(0, (width - tw) // 2)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thickness, cv2.LINE_AA)
    return frame


def render(frame, raw, status, fps, history, subtitle, top3, debug,
           center=None):
    """Build one preview image: landmarks, mirrored, then the text overlay."""
    canvas = frame.copy()
    draw_landmarks(canvas, raw)
    canvas = cv2.flip(canvas, 1)   # preview mirroring only, not model input

    draw_text(canvas, [
        f"status: {status}   fps: {fps:.1f}",
        "Q quit | C clear | D debug",
    ])

    if debug and top3:
        lines = ["debug: last top-3"] + [
            f"  {word:<12} {prob:.3f}" for word, prob in top3
        ]
        draw_text(canvas, lines, origin=(10, 95), color=(0, 255, 255), scale=0.6)

    height = canvas.shape[0]
    if history:
        _centered_text(canvas, "raw: " + " ".join(history), height - 95, 0.7,
                       (200, 255, 200))
    if subtitle:
        _centered_text(canvas, subtitle, height - 25, 1.4,
                       (255, 255, 255), thickness=3)
    if center:
        draw_centered_text(canvas, center, scale=1.2)
    return canvas


def live_fps(times):
    """Frames per second over the recent capture times."""
    if len(times) < 2:
        return 0.0
    span = times[-1] - times[0]
    return (len(times) - 1) / span if span > 0 else 0.0


# ---------------------------------------------------------------------------
# Dashboard link: state.json out, command.json in (both best-effort)
# ---------------------------------------------------------------------------
# One mutable dict holds the throttle clocks so main() needs no globals.
_DASH = {"last_write": 0.0, "last_poll": 0.0, "write_failed": False}


def _write_state_file(data):
    """Write the dashboard snapshot atomically. Never raises.

    Writes to state.json.tmp then os.replace()s it, so the dashboard never
    reads a half-written file. A failure prints once, then stays silent.
    """
    try:
        tmp = config.STATE_FILE.with_name(config.STATE_FILE.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, config.STATE_FILE)
        _DASH["write_failed"] = False
    except Exception as exc:
        if not _DASH["write_failed"]:
            _DASH["write_failed"] = True
            print(f"State: could not write state.json ({exc}).")


def _poll_command_file():
    """Read the dashboard's voice order. Returns True/False, else None.

    Missing file, bad JSON, or a non-{"voice": bool} payload all mean
    "no order": None. Never raises.
    """
    try:
        with open(config.COMMAND_FILE, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    voice = data.get("voice")
    return voice if isinstance(voice, bool) else None


# ---------------------------------------------------------------------------
# Voice output: speak each finalised sentence (non-blocking, never crashes)
# ---------------------------------------------------------------------------
_last_spoken = ""  # last sentence sent to TTS: never speak it twice in a row


def on_sentence_spoken(sentence):
    """Hook called after a sentence is sent to TTS. Does nothing for now.

    A future speech-to-text listener can mute itself here while we speak,
    so it never transcribes our own voice output.
    """


def _maybe_speak(text, voice_on):
    """Send one finalised sentence to TTS. Never raises.

    Skips empty text and repeats of the last spoken sentence; always uses
    non-blocking speak() so the camera preview never freezes. tts.py drops
    the oldest queued sentence when full, never the newest.
    """
    global _last_spoken
    if not voice_on:
        return
    text = (text or "").strip()
    if not text or text == _last_spoken:
        return
    _last_spoken = text
    try:
        tts.speak(text, blocking=False)
    except Exception as exc:  # speech must never crash the camera loop
        print(f"Voice: TTS failed ({exc}), carrying on.")
        return
    try:
        on_sentence_spoken(text)
    except Exception as exc:
        print(f"Voice: on_sentence_spoken hook failed ({exc}).")


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main():
    global _last_spoken  # reset on C so a fresh demo can be spoken again
    print("=" * 70)
    print("Sprint D/E: live ASL subtitles with grammar smoothing")
    print("Preview is mirrored for you; MediaPipe receives the unmirrored frame.")
    print(f"Settings: MIRROR_X={config.MIRROR_X} SWAP_HANDS={config.SWAP_HANDS} "
          f"X_SCALE={config.X_SCALE:.3f} FRAME_STRIDE={config.FRAME_STRIDE} "
          f"RESAMPLE={config.RESAMPLE}")
    print(f"Vocabulary: {', '.join(config.DEMO_VOCAB)} | "
          f"confidence >= {config.CONFIDENCE_THRESHOLD:.2f} "
          f"(per-word: {config.PER_WORD_THRESHOLDS or 'none'})")
    print(f"Decision: RESTRICT_TO_VOCAB={config.RESTRICT_TO_VOCAB} "
          f"MARGIN_THRESHOLD={config.MARGIN_THRESHOLD:.2f}")
    if config.USE_PROTOTYPES:
        from asl_live.calibrate import load_prototypes
        have = sorted(load_prototypes())
        print(f"Prototypes: ON (weight {config.PROTOTYPE_WEIGHT:.2f}, "
              f"{len(have)} loaded: {', '.join(have) or 'none'}); "
              f"missing file falls back to model-only")
    else:
        print("Prototypes: OFF (set USE_PROTOTYPES=True after calibrate + "
              "eval_vocab show it helps)")
    print(f"Sentence pause: {config.SENTENCE_PAUSE_SECONDS:.1f} s | "
          f"phrases: {len(config.PHRASES)}")
    voice_on = bool(config.SPEAK_SENTENCES)  # V toggles this at runtime
    print(f"Voice: {'on' if voice_on else 'off'} (V toggles, "
          f"engine={config.TTS_ENGINE})")
    print("=" * 70)

    cap = open_camera()
    landmarks = WebcamLandmarks()
    segmenter = SignSegmenter()

    history = deque(maxlen=config.HISTORY_WORDS)  # raw words, small line
    sentence = []                                 # words in this sentence
    final_text = ""                               # last finalised sentence
    last_word = None
    last_word_time = 0.0
    top3 = []
    debug = False
    frame_times = deque(maxlen=config.LIVE_FPS_WINDOW)
    latest_word = ""              # last accepted word, for the dashboard
    latest_prob = 0.0             # its confidence, for the dashboard
    raw_stream = deque(maxlen=10)  # last 10 accepted words, for the dashboard
    sentences = deque(maxlen=8)    # last 8 finalised sentences, dashboard

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed.")
                break

            now = time.monotonic()
            raw = landmarks.process(frame)
            frame_times.append(now)
            fps = live_fps(frame_times)

            # A long pause finalises the sentence being built.
            if sentence and now - last_word_time >= config.SENTENCE_PAUSE_SECONDS:
                final_text = smooth(sentence)
                sentence.clear()
                if final_text:
                    sentences.append(final_text)  # dashboard sentence history
                _maybe_speak(final_text, voice_on)
            subtitle = smooth(sentence) if sentence else final_text

            segment = segmenter.update(now, raw)
            status = "signing" if segmenter.signing else "waiting"

            if segment is not None:
                # Show the state before the (blocking) model call.
                status = "processing"
                voice_tag = f"voice {'on' if voice_on else 'off'}"
                cv2.imshow(WINDOW, render(
                    frame, raw, f"{status} | {voice_tag}", fps, history,
                    subtitle, top3, debug, center="processing...",
                ))
                cv2.waitKey(1)

                seg_raw, seg_times = segment
                try:
                    # Same transforms and resampling as settings_summary.py.
                    seq = apply_live_transforms(seg_raw, timestamps=seg_times)
                    probs = predict_sequence(seq)
                    word, prob, margin, threshold, accepted, top3 = (
                        decide_word(probs)
                    )
                    if accepted:
                        accepted_at = time.monotonic()
                        is_duplicate = (
                            word == last_word
                            and accepted_at - last_word_time
                            < config.DUPLICATE_WINDOW_SECONDS
                        )
                        if not is_duplicate:
                            # A long gap before this word also starts a new
                            # sentence (the timer above may have done it).
                            if (sentence and accepted_at - last_word_time
                                    >= config.SENTENCE_PAUSE_SECONDS):
                                final_text = smooth(sentence)
                                sentence.clear()
                                if final_text:
                                    sentences.append(final_text)  # dashboard
                                _maybe_speak(final_text, voice_on)
                            sentence.append(word)
                            history.append(word)
                            raw_stream.append(word)  # dashboard raw stream
                            latest_word, latest_prob = word, float(prob)
                            last_word = word
                            last_word_time = accepted_at
                except Exception as exc:
                    print(f"Could not score segment: {exc}")

                subtitle = smooth(sentence) if sentence else final_text
                status = "signing" if segmenter.signing else "waiting"

            # Dashboard link: obey voice orders (1 Hz), publish state (5 Hz).
            poll_now = time.monotonic()
            if poll_now - _DASH["last_poll"] >= config.COMMAND_POLL_SECONDS:
                _DASH["last_poll"] = poll_now
                ordered = _poll_command_file()
                if ordered is not None and ordered != voice_on:
                    voice_on = ordered
                    print(f"Voice: {'on' if voice_on else 'off'} (dashboard)")
                    if not voice_on:
                        try:
                            tts.stop()  # cut off speech when muted remotely
                        except Exception as exc:
                            print(f"Voice: TTS stop failed ({exc}).")
            if poll_now - _DASH["last_write"] >= config.STATE_WRITE_SECONDS:
                _DASH["last_write"] = poll_now
                _write_state_file({
                    "status": status,
                    "fps": round(float(fps), 1),
                    "voice_on": bool(voice_on),
                    "latest_word": latest_word,
                    "latest_confidence": round(float(latest_prob), 3),
                    "top3": [[w, round(float(p), 3)] for w, p in (top3 or [])[:3]],
                    "raw_words": list(raw_stream)[-10:],
                    "sentence": subtitle,
                    "history": list(sentences)[-8:],
                    "updated_at": time.time(),
                })

            voice_tag = f"voice {'on' if voice_on else 'off'}"
            cv2.imshow(WINDOW, render(
                frame, raw, f"{status} | {voice_tag}", fps, history, subtitle,
                top3, debug,
            ))
            key = cv2.waitKey(1) & 0xFF

            if key in (ESC, ord("q")):
                try:
                    tts.stop()  # silence speech on quit
                except Exception as exc:
                    print(f"Voice: TTS stop failed ({exc}).")
                break
            if key == ord("c"):
                history.clear()
                sentence.clear()
                final_text = ""
                last_word = None
                last_word_time = 0.0
                latest_word, latest_prob = "", 0.0  # dashboard shows cleared
                raw_stream.clear()
                sentences.clear()
                try:
                    tts.stop()  # silence speech on clear
                except Exception as exc:
                    print(f"Voice: TTS stop failed ({exc}).")
                _last_spoken = ""  # cleared slate: may speak the sentence again
            elif key == ord("v"):
                voice_on = not voice_on
                print(f"Voice: {'on' if voice_on else 'off'}")
                if not voice_on:
                    try:
                        tts.stop()  # cut off speech when muting
                    except Exception as exc:
                        print(f"Voice: TTS stop failed ({exc}).")
            elif key == ord("d"):
                debug = not debug

    finally:
        try:
            tts.stop()  # always silence speech on exit
        except Exception as exc:
            print(f"Voice: TTS stop failed ({exc}).")
        landmarks.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
