"""Rank the live settings using every clip recorded by diagnose_live.py.

Each clip's filename carries its intended word: <word>_<n>.npy. If a
<word>_<n>_t.npy sidecar exists it holds the capture time of every frame, so
the clip can be resampled to the training frame rate. For every combination of

    MIRROR_X {off,on} x SWAP_HANDS {off,on} x FRAME_STRIDE {1,2,3}
    x RESAMPLE {off,on} x X_SCALE {1, measured}

we score all clips with the model, then compute:
    * mean rank of the intended word (1 is perfect),
    * top-1 accuracy (fraction of clips where the intended word is first),
    * the same two numbers per word, so failing signs are easy to spot.

The winner is written to asl_live/live_settings.json, which config.py loads
the next time a script starts. Combinations close to the winner are printed so
you can see whether the result is decisive or just noise.

Usage (from the project root):
    .\\venv311\\Scripts\\python.exe -m asl_live.settings_summary
"""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Keep TensorFlow's C++ log noise down before TensorFlow is imported.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Allow both "python -m asl_live.settings_summary" and direct execution.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from asl_live import config
from asl_live.capture import apply_live_transforms
from asl_live.labels import NUM_CLASSES, WORD_TO_INDEX
from asl_live.predict import predict_sequence

CLOSE_MEAN_RANK = 0.5   # "close to the winner" = within this mean-rank gap
_WARNED = set()         # clip filenames already reported as unscorable


def rank_of(probs, index):
    """1-based position of a class when probabilities are sorted descending."""
    order = np.argsort(probs)[::-1]
    return int(np.where(order == index)[0][0]) + 1


def load_clips():
    """Return [(word, raw_array, timestamps_or_None, filename)] for each clip."""
    clips = []
    if not config.CLIPS_DIR.exists():
        return clips

    for path in sorted(config.CLIPS_DIR.glob("*.npy")):
        # Timestamp sidecars (<word>_<n>_t.npy) are loaded with their clip.
        if path.stem.endswith("_t"):
            continue
        # rpartition keeps words that themselves contain an underscore intact.
        word, sep, number = path.stem.rpartition("_")
        if not sep or not number.isdigit():
            print(f"Skipping {path.name}: expected <word>_<n>.npy")
            continue
        if word not in WORD_TO_INDEX:
            print(f"Skipping {path.name}: '{word}' is not in the label map")
            continue

        raw = np.load(path)
        if raw.ndim != 3 or raw.shape[1:] != (543, 3) or raw.shape[0] == 0:
            print(f"Skipping {path.name}: bad shape {raw.shape}")
            continue

        timestamps = None
        tpath = path.with_name(f"{path.stem}_t.npy")
        if tpath.exists():
            ts = np.load(tpath).reshape(-1).astype(np.float64)
            if ts.size == raw.shape[0] and np.isfinite(ts).all():
                timestamps = ts
            else:
                print(f"WARNING: {tpath.name} has {ts.size} timestamps for "
                      f"{raw.shape[0]} frames; resampling will be skipped.")
        clips.append((word, raw.astype(np.float32), timestamps, path.name))
    return clips


def load_measured_x_scale():
    """Read the X_SCALE measured by diagnose_live.py, or None."""
    if not config.LIVE_MEASUREMENTS_PATH.exists():
        return None
    try:
        with open(config.LIVE_MEASUREMENTS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        value = float(data["x_scale"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return value if np.isfinite(value) and value > 0 else None


def evaluate_combo(clips, mirror, swap, stride, resample, x_scale):
    """Score one setting combination over all clips."""
    ranks = []
    hits = 0
    per_word = {}
    for word, raw, timestamps, name in clips:
        seq = apply_live_transforms(
            raw,
            mirror_x=mirror,
            swap_hands=swap,
            x_scale=x_scale,
            frame_stride=stride,
            timestamps=timestamps,
            resample=resample,
        )
        stats = per_word.setdefault(word, {"ranks": [], "hits": 0})
        try:
            probs = predict_sequence(seq)
        except Exception as exc:  # e.g. no landmark detected at all
            if name not in _WARNED:
                print(f"WARNING: {name} could not be scored ({exc}); "
                      f"counted as rank {NUM_CLASSES}")
                _WARNED.add(name)
            ranks.append(NUM_CLASSES)
            stats["ranks"].append(NUM_CLASSES)
            continue
        rank = rank_of(probs, WORD_TO_INDEX[word])
        ranks.append(rank)
        stats["ranks"].append(rank)
        hit = int(rank == 1)
        hits += hit
        stats["hits"] += hit

    per_word_summary = {
        word: {
            "num_clips": len(s["ranks"]),
            "mean_rank": float(np.mean(s["ranks"])),
            "top1_accuracy": s["hits"] / len(s["ranks"]),
        }
        for word, s in sorted(per_word.items())
    }
    return {
        "MIRROR_X": bool(mirror),
        "SWAP_HANDS": bool(swap),
        "FRAME_STRIDE": int(stride),
        "RESAMPLE": bool(resample),
        "X_SCALE": float(x_scale),
        "mean_rank": float(np.mean(ranks)),
        "top1_accuracy": hits / len(clips),
        "num_clips": len(clips),
        "per_word": per_word_summary,
    }


def print_table(results):
    print()
    print(f"{'mirror':>6} {'swap':>5} {'stride':>6} {'resamp':>6} "
          f"{'xscale':>9} {'mean rank':>10} {'top-1':>7}")
    print("-" * 64)
    for r in results:
        print(f"{'on' if r['MIRROR_X'] else 'off':>6} "
              f"{'on' if r['SWAP_HANDS'] else 'off':>5} "
              f"{r['FRAME_STRIDE']:>6} "
              f"{'on' if r['RESAMPLE'] else 'off':>6} "
              f"{r['X_SCALE']:>9.3f} "
              f"{r['mean_rank']:>10.3f} {r['top1_accuracy']:>7.3f}")


def print_per_word(per_word):
    """Print mean rank and top-1 for each word, worst mean rank first."""
    print()
    print("Per word (worst mean rank first):")
    print(f"  {'word':<16} {'clips':>5} {'mean rank':>10} {'top-1':>7}")
    print("  " + "-" * 42)
    ordered = sorted(per_word.items(),
                     key=lambda item: (-item[1]["mean_rank"], item[0]))
    for word, stats in ordered:
        print(f"  {word:<16} {stats['num_clips']:>5} "
              f"{stats['mean_rank']:>10.2f} "
              f"{stats['top1_accuracy']:>7.2f}")


def main():
    clips = load_clips()
    if not clips:
        print(f"No clips found in {config.CLIPS_DIR}")
        print("Record some first with: python -m asl_live.diagnose_live")
        return 1

    words = sorted({word for word, _, _, _ in clips})
    with_timestamps = sum(1 for _, _, ts, _ in clips if ts is not None)
    print(f"Clips: {len(clips)}  words: {', '.join(words)}")
    print(f"Clips with timestamps (resample usable): "
          f"{with_timestamps}/{len(clips)}")
    if with_timestamps == 0:
        print("WARNING: no timestamp sidecars found; RESAMPLE on/off will "
              "score the same. Re-record to get <word>_<n>_t.npy files.")

    measured = load_measured_x_scale()
    if measured is None:
        print("WARNING: live_measurements.json missing; only X_SCALE = 1.0 is tested.")
        print("         Run diagnose_live.py once to measure the webcam ratio.")
        scale_options = [1.0]
    elif abs(measured - 1.0) < 1e-9:
        print("Measured X_SCALE is 1.0; the two scale columns are identical.")
        scale_options = [1.0]
    else:
        scale_options = [1.0, measured]

    num_combos = 2 * 2 * 3 * 2 * len(scale_options)
    print(f"Scoring {num_combos} combinations x {len(clips)} clips = "
          f"{num_combos * len(clips)} model calls. This can take a few minutes.")
    print()

    results = []
    done = 0
    for mirror in (False, True):
        for swap in (False, True):
            for stride in (1, 2, 3):
                for resample in (False, True):
                    for scale in scale_options:
                        done += 1
                        result = evaluate_combo(
                            clips, mirror, swap, stride, resample, scale
                        )
                        results.append(result)
                        print(f"  [{done:2d}/{num_combos}] mirror="
                              f"{'on ' if mirror else 'off'} "
                              f"swap={'on ' if swap else 'off'} stride={stride} "
                              f"resample={'on ' if resample else 'off'} "
                              f"xscale={scale:.3f} -> mean rank "
                              f"{result['mean_rank']:.3f}, top-1 "
                              f"{result['top1_accuracy']:.3f}")

    # Primary sort: lower mean rank. Tie-break: higher top-1 accuracy.
    results.sort(key=lambda r: (r["mean_rank"], -r["top1_accuracy"]))
    winner = results[0]
    close = [
        r for r in results[1:]
        if r["mean_rank"] - winner["mean_rank"] <= CLOSE_MEAN_RANK
    ]

    print_table(results)
    print()
    print("WINNER")
    print(f"  MIRROR_X={int(winner['MIRROR_X'])}  "
          f"SWAP_HANDS={int(winner['SWAP_HANDS'])}  "
          f"FRAME_STRIDE={winner['FRAME_STRIDE']}  "
          f"RESAMPLE={int(winner['RESAMPLE'])}  "
          f"X_SCALE={winner['X_SCALE']:.3f}")
    print(f"  mean rank {winner['mean_rank']:.3f} | "
          f"top-1 {winner['top1_accuracy']:.3f} over {winner['num_clips']} clips")
    print_per_word(winner["per_word"])

    if close:
        print()
        print(f"Close combinations (within {CLOSE_MEAN_RANK:.1f} mean rank):")
        for r in close:
            print(f"  mirror={int(r['MIRROR_X'])} swap={int(r['SWAP_HANDS'])} "
                  f"stride={r['FRAME_STRIDE']} resample={int(r['RESAMPLE'])} "
                  f"xscale={r['X_SCALE']:.3f} "
                  f"-> mean rank {r['mean_rank']:.3f}, "
                  f"top-1 {r['top1_accuracy']:.3f}")
    else:
        print()
        print("No combination is close: the winner is clearly ahead.")

    # Frame-rate sanity note (the third unknown).
    effective_fps = None
    if winner["RESAMPLE"]:
        effective_fps = config.RESAMPLE_FPS / winner["FRAME_STRIDE"]
    elif config.LIVE_MEASUREMENTS_PATH.exists():
        try:
            with open(config.LIVE_MEASUREMENTS_PATH, "r", encoding="utf-8") as f:
                measured_data = json.load(f)
            process_fps = float(measured_data.get("process_fps") or 0.0)
            if process_fps > 0:
                effective_fps = process_fps / winner["FRAME_STRIDE"]
        except (OSError, ValueError, TypeError):
            pass
    if effective_fps:
        how = ("resampled timeline / stride" if winner["RESAMPLE"]
               else "processed fps / stride")
        print(f"Effective frame rate: {effective_fps:.1f} fps ({how}). "
              f"Training clips are ~30 fps.")

    settings = {
        "MIRROR_X": winner["MIRROR_X"],
        "SWAP_HANDS": winner["SWAP_HANDS"],
        "X_SCALE": winner["X_SCALE"],
        "FRAME_STRIDE": winner["FRAME_STRIDE"],
        "RESAMPLE": winner["RESAMPLE"],
        "mean_rank": winner["mean_rank"],
        "top1_accuracy": winner["top1_accuracy"],
        "num_clips": winner["num_clips"],
        "words": words,
        "per_word": winner["per_word"],
        "effective_fps": effective_fps,
        "close_combinations": [
            {k: r[k] for k in
             ("MIRROR_X", "SWAP_HANDS", "FRAME_STRIDE", "RESAMPLE", "X_SCALE",
              "mean_rank", "top1_accuracy")}
            for r in close
        ],
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    with open(config.LIVE_SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)

    print()
    print(f"Saved winner: {config.LIVE_SETTINGS_PATH}")
    print("Restart any running script (or re-import config) to use it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
