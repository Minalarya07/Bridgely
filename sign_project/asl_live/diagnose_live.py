"""Interactive webcam diagnosis for Sprint B/C.

What it does, in order:
  1. asks for the intended word (must exist in the 250-word label map),
  2. measures your webcam face ratio and frame rate,
  3. shows a mirrored preview (display only; MediaPipe gets the raw frame),
  4. SPACE -> 3-2-1 countdown -> 3-second recording,
  5. saves the RAW landmarks to asl_live/clips/<word>_<n>.npy and the capture
     time of every frame to <word>_<n>_t.npy (seconds since the first frame),
  6. runs the model for every combination of
        MIRROR_X {off,on} x SWAP_HANDS {off,on} x FRAME_STRIDE {1,2,3}
        x RESAMPLE {off,on}
     each with X_SCALE = 1 and with X_SCALE = dataset_ratio / webcam_ratio,
  7. prints top-1, its probability and the rank of the intended word,
     then the top-5 for the best combination.

Nothing is trained or modified here. Clips stay raw, so you can re-score them
later with settings_summary.py after recording more words.

Usage (from the project root):
    .\\venv311\\Scripts\\python.exe -m asl_live.diagnose_live
"""
import json
import os
import sys
import time
from pathlib import Path

# Keep TensorFlow's C++ log noise down before TensorFlow is imported.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Allow both "python -m asl_live.diagnose_live" and direct execution.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from asl_live import config
from asl_live.capture import (
    WebcamLandmarks,
    apply_live_transforms,
    draw_centered_text,
    draw_landmarks,
    draw_text,
    measure_fps,
    open_camera,
)
from asl_live.dataset_stats import face_ratio_from_frame, load_or_compute_stats
from asl_live.labels import WORD_TO_INDEX
from asl_live.predict import predict_sequence, top_k

WINDOW = "ASL live diagnosis (preview is mirrored)"
SPACE = 32
ESC = 27


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def ask_word():
    """Ask until the user types a word that exists in the label map."""
    while True:
        raw = input("Intended word (must be in the 250-word label map): ").strip()
        if raw in WORD_TO_INDEX:
            return raw
        if raw.lower() in WORD_TO_INDEX:
            return raw.lower()

        print(f"'{raw}' is not in the label map.")
        if raw:
            near = [w for w in WORD_TO_INDEX if raw.lower() in w.lower()]
            if near:
                print("  Similar labels:", ", ".join(sorted(near)[:10]))
        print("  Example labels: hello, thankyou, yes, no, water, home")
        print()


def next_clip_path(word):
    """Return clips/<word>_<n>.npy with the first unused n."""
    config.CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    n = 1
    while (config.CLIPS_DIR / f"{word}_{n}.npy").exists():
        n += 1
    return config.CLIPS_DIR / f"{word}_{n}.npy"


def timestamp_path(clip_path):
    """Return the timestamp sidecar for a clip: <word>_<n>_t.npy."""
    return clip_path.with_name(f"{clip_path.stem}_t.npy")


def rank_of(probs, index):
    """1-based position of a class when probabilities are sorted descending."""
    order = np.argsort(probs)[::-1]
    return int(np.where(order == index)[0][0]) + 1


def show(frame, raw=None, lines=(), big=None):
    """Draw landmarks, flip for display only, add text, and show the window."""
    canvas = frame.copy()
    if raw is not None:
        draw_landmarks(canvas, raw)
    canvas = cv2.flip(canvas, 1)          # preview mirroring, not model input
    if lines:
        draw_text(canvas, lines)
    if big is not None:
        draw_centered_text(canvas, big)
    cv2.imshow(WINDOW, canvas)


def should_quit(key):
    """True for Q/ESC or when the preview window was closed."""
    if key in (ESC, ord("q")):
        return True
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


# ---------------------------------------------------------------------------
# Measurement and recording
# ---------------------------------------------------------------------------
def measure_face_ratio_and_fps(cap, landmarks):
    """Measure the webcam face ratio exactly like dataset_stats.py.

    Runs for FACE_RATIO_SECONDS. Each processed frame gives one
    (face width / face height) value; the result is the median. The number of
    processed frames per second is also returned, which is the real rate the
    model will see while recording.
    """
    print(f"Measuring webcam face ratio for {config.FACE_RATIO_SECONDS:.0f} s "
          "(look at the camera, face fully visible)...")
    ratios = []
    frames = 0
    start = time.monotonic()
    while time.monotonic() - start < config.FACE_RATIO_SECONDS:
        ok, frame = cap.read()
        if not ok:
            break
        raw = landmarks.process(frame)
        ratio = face_ratio_from_frame(raw)
        if ratio is not None:
            ratios.append(ratio)
        frames += 1
        show(frame, raw, lines=[
            "Measuring face ratio - hold still",
            f"frames with face: {len(ratios)}/{frames}",
        ])
        if should_quit(cv2.waitKey(1) & 0xFF):
            break

    elapsed = time.monotonic() - start
    process_fps = frames / elapsed if elapsed > 0 else 0.0
    median_ratio = float(np.median(ratios)) if ratios else None
    return median_ratio, process_fps


def countdown(cap, seconds=None):
    """Show 3-2-1. Frames are displayed but not used for the model."""
    seconds = config.COUNTDOWN_SECONDS if seconds is None else seconds
    start = time.monotonic()
    while True:
        remaining = seconds - (time.monotonic() - start)
        if remaining <= 0:
            break
        ok, frame = cap.read()
        if not ok:
            break
        show(frame, big=str(int(np.ceil(remaining))))
        cv2.waitKey(1)


def record_clip(cap, landmarks, seconds=None):
    """Record raw [T, 543, 3] landmarks and one timestamp per frame.

    Timestamps are seconds on a monotonic clock, relative to the first frame.
    They let the model grid resample the clip onto the training frame rate.
    """
    seconds = config.RECORD_SECONDS if seconds is None else seconds
    frames = []
    times = []
    start = time.monotonic()
    while time.monotonic() - start < seconds:
        ok, frame = cap.read()
        if not ok:
            break
        captured = time.monotonic()
        raw = landmarks.process(frame)
        frames.append(raw)
        times.append(captured)
        elapsed = captured - start
        show(frame, raw, lines=[
            f"RECORDING  {elapsed:.1f}/{seconds:.1f} s",
            f"frames: {len(frames)}",
        ])
        cv2.waitKey(1)
    if not frames:
        return None, None
    raw_clip = np.stack(frames).astype(np.float32)
    timestamps = np.asarray(times, dtype=np.float64) - times[0]
    return raw_clip, timestamps


# ---------------------------------------------------------------------------
# Model grid
# ---------------------------------------------------------------------------
def run_grid(raw, intended_word, measured_x_scale, timestamps=None):
    """Score every setting combination on one raw clip.

    Returns (rows, best_row). Each row is a dict with the settings, top-1 word,
    its probability, the intended word's rank, and the full probability vector.
    """
    intended = WORD_TO_INDEX[intended_word]
    scales = [("1.0", 1.0), (f"{measured_x_scale:.3f}", measured_x_scale)]
    if abs(measured_x_scale - 1.0) < 1e-9:
        print("Note: measured X_SCALE is 1.0, so the two scale columns match.")
    can_resample = timestamps is not None
    if not can_resample:
        print("Note: no timestamps for this clip; RESAMPLE is skipped.")

    rows = []
    resample_options = (False, True) if can_resample else (False,)
    total = 2 * 2 * 3 * len(resample_options) * len(scales)
    done = 0

    for mirror in (False, True):
        for swap in (False, True):
            for stride in (1, 2, 3):
                for resample in resample_options:
                    for scale_label, scale in scales:
                        done += 1
                        seq = apply_live_transforms(
                            raw,
                            mirror_x=mirror,
                            swap_hands=swap,
                            x_scale=scale,
                            frame_stride=stride,
                            timestamps=timestamps,
                            resample=resample,
                        )
                        try:
                            probs = predict_sequence(seq)
                        except Exception as exc:  # e.g. no landmark detected at all
                            print(f"  ERROR: model could not score this clip: {exc}")
                            return [], None
                        word, prob = top_k(probs, k=1)[0]
                        row = {
                            "MIRROR_X": mirror,
                            "SWAP_HANDS": swap,
                            "FRAME_STRIDE": stride,
                            "RESAMPLE": resample,
                            "X_SCALE": scale,
                            "scale_label": scale_label,
                            "top1": word,
                            "prob": prob,
                            "rank": rank_of(probs, intended),
                            "probs": probs,
                            "frames": int(seq.shape[0]),
                        }
                        rows.append(row)
                        print(f"  [{done:2d}/{total}] mirror={'on ' if mirror else 'off'} "
                              f"swap={'on ' if swap else 'off'} stride={stride} "
                              f"resample={'on ' if resample else 'off'} "
                              f"xscale={scale_label:>8} -> {word} ({prob:.3f}), "
                              f"rank {row['rank']}")
                        cv2.waitKey(1)  # keep the preview window responsive

    # Best = intended word ranked first; break ties by higher top-1 probability.
    best = min(rows, key=lambda r: (r["rank"], -r["prob"]))
    return rows, best


def print_grid(rows, best, intended_word):
    print()
    print(f"{'mirror':>6} {'swap':>5} {'stride':>6} {'resamp':>6} "
          f"{'xscale':>9} {'top1':<16} {'prob':>6} {'rank':>4}")
    print("-" * 70)
    for r in rows:
        print(f"{'on' if r['MIRROR_X'] else 'off':>6} "
              f"{'on' if r['SWAP_HANDS'] else 'off':>5} "
              f"{r['FRAME_STRIDE']:>6} "
              f"{'on' if r['RESAMPLE'] else 'off':>6} "
              f"{r['scale_label']:>9} "
              f"{r['top1']:<16} {r['prob']:>6.3f} {r['rank']:>4}")

    print()
    print("Best combination for this clip:")
    print(f"  MIRROR_X={int(best['MIRROR_X'])}  "
          f"SWAP_HANDS={int(best['SWAP_HANDS'])}  "
          f"FRAME_STRIDE={best['FRAME_STRIDE']}  "
          f"RESAMPLE={int(best['RESAMPLE'])}  "
          f"X_SCALE={best['X_SCALE']:.3f}  ({best['frames']} frames)")
    print(f"  intended '{intended_word}' rank = {best['rank']}")
    print("  top-5: " + "  ".join(
        f"{word}({prob:.3f})" for word, prob in top_k(best["probs"], k=5)
    ))


def save_measurements(dataset_ratio, webcam_ratio, x_scale,
                      camera_fps, process_fps):
    data = {
        "dataset_face_ratio": dataset_ratio,
        "webcam_face_ratio": webcam_ratio,
        "x_scale": x_scale,
        "camera_fps": camera_fps,
        "process_fps": process_fps,
        "face_ratio_seconds": config.FACE_RATIO_SECONDS,
    }
    config.LIVE_MEASUREMENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(config.LIVE_MEASUREMENTS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return data


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("Sprint B/C webcam diagnosis")
    print("Preview is mirrored for you; MediaPipe receives the unmirrored frame.")
    print(f"Settings currently loaded from config: MIRROR_X={config.MIRROR_X} "
          f"SWAP_HANDS={config.SWAP_HANDS} X_SCALE={config.X_SCALE:.3f} "
          f"FRAME_STRIDE={config.FRAME_STRIDE} RESAMPLE={config.RESAMPLE}")
    print("=" * 70)
    print()

    word = ask_word()

    # Dataset geometry: cached JSON if present, otherwise measured now.
    stats = load_or_compute_stats()
    dataset_ratio = float(stats["face_ratio"]["median"])
    print(f"Dataset face ratio (from golden samples): {dataset_ratio:.3f}")

    cap = open_camera()
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera frame size: {actual_w}x{actual_h} "
          f"(requested {config.CAMERA_WIDTH}x{config.CAMERA_HEIGHT})")
    print(f"Holistic model_complexity={config.HOLISTIC_MODEL_COMPLEXITY} "
          f"| refine_face_landmarks=False")
    landmarks = WebcamLandmarks()
    try:
        webcam_ratio, process_fps = measure_face_ratio_and_fps(cap, landmarks)
        camera_fps = measure_fps(cap, seconds=1.0)

        if webcam_ratio is None or not np.isfinite(webcam_ratio) or webcam_ratio <= 0:
            print("WARNING: no face measured; falling back to X_SCALE = 1.0")
            x_scale = 1.0
        else:
            x_scale = dataset_ratio / webcam_ratio

        webcam_text = "n/a" if webcam_ratio is None else f"{webcam_ratio:.3f}"
        print()
        print(f"Webcam face ratio: {webcam_text}")
        print(f"Measured X_SCALE = dataset_ratio / webcam_ratio = {x_scale:.3f}")
        print(f"Camera fps (raw read): {camera_fps:.1f} | "
              f"processed fps: {process_fps:.1f}")
        save_measurements(dataset_ratio, webcam_ratio, x_scale,
                          camera_fps, process_fps)
        print(f"Saved measurements: {config.LIVE_MEASUREMENTS_PATH}")
        print()
        print("SPACE = record one take | Q/ESC = quit")
        print()

        # Preview + record loop. The intended word stays fixed for this run,
        # so you can record several takes of the same word back to back.
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed.")
                break
            raw = landmarks.process(frame)
            next_path = next_clip_path(word)
            show(frame, raw, lines=[
                f"word: {word}   next clip: {next_path.name}",
                f"dataset ratio {dataset_ratio:.3f} | webcam "
                f"{webcam_text} | X_SCALE {x_scale:.3f}",
                f"camera {camera_fps:.1f} fps | processed {process_fps:.1f} fps",
                "SPACE = record 3 s | Q = quit",
            ])
            key = cv2.waitKey(1) & 0xFF
            if should_quit(key):
                break
            if key != SPACE:
                continue

            # Record one take.
            countdown(cap)
            raw_clip, timestamps = record_clip(cap, landmarks)
            if raw_clip is None:
                print("No frames recorded; try again.")
                continue

            path = next_clip_path(word)
            tpath = timestamp_path(path)
            np.save(path, raw_clip)
            np.save(tpath, timestamps)
            duration = float(timestamps[-1]) if len(timestamps) else 0.0
            print(f"\nSaved {raw_clip.shape[0]} frames in {duration:.2f} s "
                  f"({raw_clip.shape[0] / duration if duration > 0 else 0:.1f} fps)")
            print(f"  landmarks -> {path}")
            print(f"  timestamps -> {tpath}")

            # Score every combination on this clip (48 with resample on/off).
            print("Running the model grid (48 combinations)...")
            rows, best = run_grid(raw_clip, word, x_scale, timestamps)
            if best is None:
                print("This clip could not be scored. Check that your face and "
                      "hands are in frame, then record another take with SPACE.")
                continue
            print_grid(rows, best, word)
            print()
            print(f"Record another take of '{word}' with SPACE, or Q to quit.")

    finally:
        landmarks.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
