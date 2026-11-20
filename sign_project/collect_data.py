"""Sprint 1: record sign samples as landmark sequences.

Usage:
    python collect_data.py --person me
    python collect_data.py --person friend1 --camera 0

Controls (click the video window first):
    SPACE  start a recording (3-2-1 countdown, then 2 seconds are captured)
    N / P  next / previous sign
    U      undo (delete) the last saved sample
    Q      quit

How to record a good sample:
  * Start with hands down at rest. When the countdown hits 0, perform the sign ONCE.
  * Keep both shoulders and both hands inside the frame.
  * Vary lighting, distance and speed a little between samples.
  * Different people = better model. Use a different --person name for each.
"""
import argparse
import sys
import time

import cv2
import numpy as np

from config import DATA_DIR, RECORD_SECONDS, SAMPLES_PER_SIGN, SEQ_LEN, SIGNS
from landmarks import LandmarkExtractor

COUNTDOWN_SECONDS = 3
WINDOW_NAME = "collect_data"


def open_camera(primary, fallback=None):
    """Open a camera, trying the requested index, a fallback, then 0-3.

    On Windows CAP_DSHOW is tried first because the default MSMF backend can be
    slow or fail to open some USB webcams.
    """
    indices = []
    for idx in (primary, fallback, 0, 1, 2, 3):
        if idx is not None and idx not in indices:
            indices.append(idx)

    if sys.platform.startswith("win"):
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_ANY]

    for idx in indices:
        for backend in backends:
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    print(f"Camera {idx} opened (backend {backend}).")
                    return cap
            cap.release()
    return None


def focus_window(title):
    """Best-effort: bring the OpenCV window to the foreground on Windows."""
    if not sys.platform.startswith("win"):
        return
    try:
        import ctypes

        hwnd = ctypes.windll.user32.FindWindowW(None, title)
        if hwnd:
            ctypes.windll.user32.SetForegroundWindow(hwnd)
    except Exception:  # noqa: BLE001
        pass


def resample(seq, n):
    """Pick n evenly spaced frames from a variable-length sequence."""
    idx = np.linspace(0, len(seq) - 1, n).round().astype(int)
    return np.stack([seq[i] for i in idx])


def count_samples(sign):
    d = DATA_DIR / sign
    return len(list(d.glob("*.npy"))) if d.exists() else 0


def put(img, text, y, scale=0.7, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3)
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", default="p1", help="who is signing (used in file names)")
    ap.add_argument("--camera", type=int, default=0, help="preferred camera index")
    ap.add_argument("--camera-fallback", type=int, default=None,
                    help="camera index to try if --camera fails")
    args = ap.parse_args()

    cap = open_camera(args.camera, args.camera_fallback)
    if cap is None:
        raise SystemExit(
            "Cannot open any camera. Try --camera 1 --camera-fallback 0 "
            "and close other apps that use the camera."
        )
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    extractor = LandmarkExtractor()
    sign_i = 0
    state = "idle"  # idle -> countdown -> recording -> idle
    countdown_end = rec_end = 0.0
    frames, hand_frames = [], 0
    last_saved = {}
    message = "Press SPACE to record"
    read_fails = 0

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    focus_window(WINDOW_NAME)

    while True:
        ok, frame = cap.read()
        if not ok:
            read_fails += 1
            if read_fails >= 30:
                print("Camera stopped returning frames.")
                break
            time.sleep(0.01)
            continue
        read_fails = 0
        results = extractor.process(frame)       # process the UN-flipped frame
        feat, hands_seen = extractor.features(results)
        extractor.draw(frame, results)
        view = cv2.flip(frame, 1)                # flip only for display
        now = time.time()
        sign = SIGNS[sign_i]

        if state == "countdown":
            remaining = countdown_end - now
            if remaining <= 0:
                state, frames, hand_frames = "recording", [], 0
                rec_end = now + RECORD_SECONDS
            else:
                put(view, str(int(remaining) + 1), 200, scale=5, color=(0, 255, 255), thick=8)
        elif state == "recording":
            frames.append(feat)
            hand_frames += int(hands_seen)
            put(view, "REC", 60, scale=1.2, color=(0, 0, 255), thick=3)
            if now >= rec_end:
                state = "idle"
                if len(frames) < 10 or hand_frames / len(frames) < 0.5:
                    message = "Rejected: hands not visible enough. Try again."
                else:
                    seq = resample(frames, SEQ_LEN)
                    out_dir = DATA_DIR / sign
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out_path = out_dir / f"{args.person}_{int(now * 1000)}.npy"
                    np.save(out_path, seq)
                    last_saved[sign] = out_path
                    message = f"Saved {out_path.name}"

        n = count_samples(sign)
        put(view, f"Sign {sign_i + 1}/{len(SIGNS)}: {sign.upper()}", view.shape[0] - 90, 1.0,
            (0, 255, 0) if n >= SAMPLES_PER_SIGN else (255, 255, 255))
        put(view, f"Samples: {n}/{SAMPLES_PER_SIGN}   person: {args.person}", view.shape[0] - 55)
        put(view, message, view.shape[0] - 20, 0.6, (200, 200, 255), 1)
        cv2.imshow(WINDOW_NAME, view)

        key = cv2.waitKey(10) & 0xFF
        if key in (ord("q"), ord("Q"), 27):      # Q or ESC
            break
        elif key == 32 and state == "idle":      # SPACE
            state = "countdown"
            countdown_end = now + COUNTDOWN_SECONDS
            message = "Get ready..."
        elif key in (ord("n"), ord("N")) and state == "idle":
            sign_i = (sign_i + 1) % len(SIGNS)
            message = "Press SPACE to record"
        elif key in (ord("p"), ord("P")) and state == "idle":
            sign_i = (sign_i - 1) % len(SIGNS)
            message = "Press SPACE to record"
        elif key in (ord("u"), ord("U")) and state == "idle":
            path = last_saved.get(sign)
            if path is not None and path.exists():
                path.unlink()
                message = f"Deleted {path.name}"
            else:
                message = "Nothing to undo for this sign"
            last_saved.pop(sign, None)

    cap.release()
    cv2.destroyAllWindows()
    print("\nSamples per sign:")
    for s in SIGNS:
        print(f"  {s:12s} {count_samples(s)}")


if __name__ == "__main__":
    main()
