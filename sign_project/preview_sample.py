"""Play a saved landmark sequence as a simple stick figure.

Usage:
    python preview_sample.py hello data/hello/alice_1700000000000.npy
    python preview_sample.py hello alice_1700000000000.npy

The second form looks for the file inside data/<sign>/. The animation shows the
landmarks exactly as they were recorded: data is NOT mirrored. Only the live
camera preview in collect_data.py is flipped.

Controls:
    SPACE  pause / resume
    R      restart
    Q/ESC  quit
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from config import DATA_DIR, SEQ_LEN, SIGNS
from landmarks import FEATURE_DIM

# Feature layout from landmarks.py: 7 pose points (nose, shoulders, elbows,
# wrists), then left hand, right hand (each 21 points, shoulder-relative).
POSE_CONNECTIONS = [
    (0, 1), (0, 2),          # nose to shoulders
    (1, 2),                  # shoulder line
    (1, 3), (3, 5),          # left arm
    (2, 4), (4, 6),          # right arm
]
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
LEFT_HAND = slice(21, 84)    # shoulder-relative, directly drawable
RIGHT_HAND = slice(147, 210)  # shoulder-relative, directly drawable
LEFT_COLOR = (0, 165, 255)   # BGR orange
RIGHT_COLOR = (255, 128, 0)  # BGR blue
POSE_COLOR = (0, 255, 0)     # BGR green

CANVAS = 720
SCALE = 150.0


def put_text(img, text, org, scale=0.6, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thick, cv2.LINE_AA)


def draw_frame(frame, sign, sample_name, index, total):
    canvas = np.zeros((CANVAS, CANVAS, 3), dtype=np.uint8)
    cx, cy = CANVAS // 2, int(CANVAS * 0.48)

    def to_px(x, y):
        return int(round(cx + x * SCALE)), int(round(cy + y * SCALE))

    pose = frame[:21].reshape(7, 3)
    if np.allclose(pose, 0):
        put_text(canvas, "No pose in this frame", (cx - 130, cy), 0.8, (0, 0, 255))
    else:
        pts = [to_px(p[0], p[1]) for p in pose]
        for a, b in POSE_CONNECTIONS:
            cv2.line(canvas, pts[a], pts[b], POSE_COLOR, 2, cv2.LINE_AA)
        cv2.circle(canvas, pts[0], max(5, int(0.12 * SCALE)), POSE_COLOR, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(canvas, p, 4, POSE_COLOR, -1, cv2.LINE_AA)

    for hand_slice, color in ((LEFT_HAND, LEFT_COLOR), (RIGHT_HAND, RIGHT_COLOR)):
        hand = frame[hand_slice].reshape(21, 3)
        if np.allclose(hand, 0):
            continue
        pts = [to_px(p[0], p[1]) for p in hand]
        for a, b in HAND_CONNECTIONS:
            cv2.line(canvas, pts[a], pts[b], color, 1, cv2.LINE_AA)
        for p in pts:
            cv2.circle(canvas, p, 2, color, -1, cv2.LINE_AA)

    put_text(canvas, f"{sign}: {sample_name}", (12, 26), 0.6)
    put_text(canvas, f"Frame {index + 1}/{total}", (12, 50), 0.55)
    put_text(canvas, "UN-MIRRORED data (as recorded)", (12, CANVAS - 44), 0.55,
             (0, 255, 255))
    put_text(canvas, "SPACE pause | R restart | Q/ESC quit", (12, CANVAS - 16), 0.5)
    put_text(canvas, "pose", (CANVAS - 120, 26), 0.5, POSE_COLOR)
    put_text(canvas, "left hand", (CANVAS - 120, 48), 0.5, LEFT_COLOR)
    put_text(canvas, "right hand", (CANVAS - 120, 70), 0.5, RIGHT_COLOR)
    return canvas


def resolve_sample(sign, sample):
    path = Path(sample)
    candidates = [path]
    if not path.is_absolute():
        candidates += [DATA_DIR / sign / sample, DATA_DIR / sample]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    tried = ", ".join(str(c) for c in candidates)
    raise SystemExit(f"Sample not found. Tried: {tried}")


def main():
    ap = argparse.ArgumentParser(description="Preview a recorded landmark sequence.")
    ap.add_argument("sign", help="sign name, e.g. hello")
    ap.add_argument("sample", help="path to .npy, or filename inside data/<sign>/")
    ap.add_argument("--fps", type=float, default=15.0, help="playback speed (default 15)")
    ap.add_argument("--loop", action="store_true", help="loop the animation")
    args = ap.parse_args()

    path = resolve_sample(args.sign, args.sample)
    if args.sign not in SIGNS:
        print(f"WARNING: '{args.sign}' is not in config.SIGNS.")
    if path.parent.name != args.sign:
        print(f"WARNING: sample is inside '{path.parent.name}', not '{args.sign}'.")

    seq = np.load(path, allow_pickle=False)
    if seq.ndim != 2 or seq.shape[1] != FEATURE_DIM:
        raise SystemExit(
            f"Unexpected shape {seq.shape}; expected ({SEQ_LEN}, {FEATURE_DIM})."
        )
    if seq.shape[0] != SEQ_LEN:
        print(f"WARNING: {seq.shape[0]} frames, expected {SEQ_LEN}.")
    if np.issubdtype(seq.dtype, np.floating) and np.isnan(seq).any():
        print(f"WARNING: {int(np.isnan(seq).sum())} NaN value(s); drawing them as zero.")
        seq = np.nan_to_num(seq, nan=0.0)

    print(f"Previewing {path} ({seq.shape[0]} frames, un-mirrored).")
    print("SPACE pause/resume, R restart, Q/ESC quit.")

    delay = max(1, int(1000.0 / args.fps)) if args.fps > 0 else 66
    window = f"preview_sample - {args.sign}"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, CANVAS, CANVAS)

    index = 0
    paused = False
    try:
        while True:
            canvas = draw_frame(seq[index], args.sign, path.name, index, len(seq))
            cv2.imshow(window, canvas)
            key = cv2.waitKey(0 if paused else delay) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break
            if key == 32:  # SPACE
                paused = not paused
                continue
            if key in (ord("r"), ord("R")):
                index = 0
                paused = False
                continue
            if not paused:
                index += 1
                if index >= len(seq):
                    if args.loop:
                        index = 0
                    else:
                        break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
