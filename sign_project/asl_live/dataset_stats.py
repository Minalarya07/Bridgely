"""Measure the training data's geometry so the webcam can copy it.

The 60 golden sample parquet files are from the Kaggle "asl-signs" training
set. Before trusting a webcam, we need to know what the model saw in training:

  1. how many frames a sign usually lasts,
  2. the face's width/height ratio in normalised image coordinates
     (this exposes the training aspect ratio, e.g. a portrait phone),
  3. which hand block is present more often and where it sits in x
     (this exposes whether the training frames were mirrored).

Output: asl_live/dataset_stats.json

Usage (from the project root):
    .\\venv311\\Scripts\\python.exe -m asl_live.dataset_stats
"""
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

# Allow both "python -m asl_live.dataset_stats" and direct execution.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from asl_live.config import DATASET_STATS_PATH, SAMPLES_ZIP

# Kaggle landmark layout: each parquet row is (frame, type, landmark_index).
TYPE_OFFSET = {"face": 0, "left_hand": 468, "pose": 489, "right_hand": 522}
N_LANDMARKS = 543
FACE = slice(0, 468)
LEFT_HAND = slice(468, 489)
RIGHT_HAND = slice(522, 543)


def read_parquet_member(zf, member):
    """Read one parquet file from the zip into [T, 543, 3]; NaN = missing.

    Same reader as test_golden.py: place every row at
    (frame, type_offset + landmark_index) instead of trusting row order.
    """
    import pyarrow.parquet as pq

    table = pq.read_table(
        io.BytesIO(zf.read(member)),
        columns=["frame", "type", "landmark_index", "x", "y", "z"],
    )
    frame = table["frame"].to_numpy()
    types = table["type"].to_pylist()
    landmark_index = table["landmark_index"].to_numpy()

    offsets = np.fromiter(
        (TYPE_OFFSET[t] for t in types), dtype=np.int64, count=len(types)
    )
    index = offsets + landmark_index
    if index.size and (index.min() < 0 or index.max() >= N_LANDMARKS):
        raise ValueError("landmark index out of range")

    frames, inverse = np.unique(frame, return_inverse=True)
    raw = np.full((len(frames), N_LANDMARKS, 3), np.nan, dtype=np.float32)
    for j, column in enumerate(("x", "y", "z")):
        raw[inverse, index, j] = (
            table[column].to_numpy(zero_copy_only=False).astype(np.float32)
        )
    return raw


def face_ratio_from_frame(raw_frame):
    """Return face width/height for one frame, or None if the face is missing.

    "Width" and "height" use the 2nd and 98th percentiles of the 468 face
    points, so a few wild points cannot stretch the box. The ratio is in
    normalised image coordinates, which is exactly where aspect ratio shows up:
    a portrait phone gives a larger ratio than a landscape laptop webcam.
    """
    face = raw_frame[FACE, :2]
    x = face[:, 0]
    y = face[:, 1]
    if np.isnan(x).all() or np.isnan(y).all():
        return None

    x_lo, x_hi = np.nanpercentile(x, [2, 98])
    y_lo, y_hi = np.nanpercentile(y, [2, 98])
    if not np.isfinite([x_lo, x_hi, y_lo, y_hi]).all():
        return None
    if (y_hi - y_lo) <= 1e-6:
        return None
    return float((x_hi - x_lo) / (y_hi - y_lo))


def face_ratios_from_sequence(raw):
    """Return one width/height ratio per frame that has a detected face."""
    ratios = []
    for frame in raw:
        ratio = face_ratio_from_frame(frame)
        if ratio is not None:
            ratios.append(ratio)
    return ratios


def _hand_present_mask(raw, hand_slice):
    """True for frames where at least one landmark of that hand is detected."""
    return ~np.isnan(raw[:, hand_slice, 0]).all(axis=1)


def compute_dataset_stats():
    """Read every golden sample and return the statistics dictionary."""
    lengths = []
    face_ratios = []
    left_frames = right_frames = total_frames = 0
    left_x_sum = right_x_sum = 0.0
    left_x_count = right_x_count = 0
    samples_with_left = samples_with_right = 0
    signs = []

    with zipfile.ZipFile(SAMPLES_ZIP) as zf:
        rows = list(csv.DictReader(
            io.StringIO(zf.read("samples.csv").decode("utf-8"))
        ))

        for row in rows:
            member = row["file"].strip()
            signs.append(row["sign"].strip())
            raw = read_parquet_member(zf, member)

            # Sequence length = number of distinct frame indices in the file.
            lengths.append(int(raw.shape[0]))

            ratios = face_ratios_from_sequence(raw)
            face_ratios.extend(ratios)

            left_mask = _hand_present_mask(raw, LEFT_HAND)
            right_mask = _hand_present_mask(raw, RIGHT_HAND)
            total_frames += raw.shape[0]
            left_frames += int(left_mask.sum())
            right_frames += int(right_mask.sum())
            samples_with_left += int(left_mask.any())
            samples_with_right += int(right_mask.any())

            # Mean x over all detected points of each hand (NaN ignored).
            left_x = raw[:, LEFT_HAND, 0]
            right_x = raw[:, RIGHT_HAND, 0]
            if np.isfinite(left_x).any():
                left_x_sum += float(np.nansum(left_x))
                left_x_count += int(np.isfinite(left_x).sum())
            if np.isfinite(right_x).any():
                right_x_sum += float(np.nansum(right_x))
                right_x_count += int(np.isfinite(right_x).sum())

    if not lengths:
        raise RuntimeError(f"No samples found in {SAMPLES_ZIP}")
    if not face_ratios:
        raise RuntimeError("No frame contains a detected face")

    return {
        "source": str(SAMPLES_ZIP),
        "num_samples": len(lengths),
        "sequence_length_frames": {
            "median": float(np.median(lengths)),
            "min": int(np.min(lengths)),
            "max": int(np.max(lengths)),
            "mean": float(np.mean(lengths)),
        },
        "face_ratio": {
            "description": "per frame: (x p98 - x p2) / (y p98 - y p2) over 468 face points",
            "median": float(np.median(face_ratios)),
            "min": float(np.min(face_ratios)),
            "max": float(np.max(face_ratios)),
            "frames_used": len(face_ratios),
        },
        "hands": {
            "description": "present = at least one of the 21 points has a non-NaN x; "
                           "mean_x is over all detected points of that hand",
            "frames_total": total_frames,
            "left_present_frames": left_frames,
            "right_present_frames": right_frames,
            "left_present_fraction": left_frames / total_frames,
            "right_present_fraction": right_frames / total_frames,
            "left_mean_x": left_x_sum / left_x_count if left_x_count else None,
            "right_mean_x": right_x_sum / right_x_count if right_x_count else None,
            "samples_with_left": samples_with_left,
            "samples_with_right": samples_with_right,
            "num_samples": len(lengths),
        },
        "signs": sorted(set(signs)),
    }


def load_or_compute_stats():
    """Return saved stats when possible, otherwise compute and save them."""
    if DATASET_STATS_PATH.exists():
        try:
            with open(DATASET_STATS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            pass
    stats = compute_dataset_stats()
    save_stats(stats)
    return stats


def save_stats(stats):
    DATASET_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DATASET_STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)


def main():
    stats = compute_dataset_stats()
    save_stats(stats)

    lengths = stats["sequence_length_frames"]
    face = stats["face_ratio"]
    hands = stats["hands"]

    print(f"Samples: {stats['num_samples']} from {SAMPLES_ZIP}")
    print()
    print("Sequence length (frames):")
    print(f"  median {lengths['median']:.1f}   min {lengths['min']}   "
          f"max {lengths['max']}   mean {lengths['mean']:.1f}")
    print()
    print("Face width/height ratio (normalised coordinates):")
    print(f"  median {face['median']:.3f}   min {face['min']:.3f}   "
          f"max {face['max']:.3f}   ({face['frames_used']} frames)")
    print()
    print("Hands:")
    print(f"  left_hand  present {hands['left_present_fraction'] * 100:5.1f}% of frames"
          f"   mean x {hands['left_mean_x']:.3f}")
    print(f"  right_hand present {hands['right_present_fraction'] * 100:5.1f}% of frames"
          f"   mean x {hands['right_mean_x']:.3f}")
    print(f"  clips with left {hands['samples_with_left']}/{hands['num_samples']}, "
          f"with right {hands['samples_with_right']}/{hands['num_samples']}")
    print()
    print(f"Saved: {DATASET_STATS_PATH}")


if __name__ == "__main__":
    main()
