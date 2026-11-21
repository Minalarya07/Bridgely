"""Golden plumbing test on the provided sample parquet files.

Usage (from the project root):
    .\\venv311\\Scripts\\python.exe -m asl_live.test_golden

These files come from the training set, so high accuracy only proves that the
plumbing (parquet -> raw landmarks -> preprocessing -> padding -> weights ->
labels) is correct. It does NOT prove generalisation to a webcam.
"""
import argparse
import csv
import io
import os
import sys
import zipfile
from pathlib import Path

# Keep TensorFlow's C++ log noise down before TensorFlow is imported.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Allow both "python -m asl_live.test_golden" and "python asl_live/test_golden.py".
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from asl_live.config import SAMPLES_ZIP
from asl_live.labels import INDEX_TO_SIGN, WORD_TO_INDEX
from asl_live.predict import predict_sequence, top_k

TYPE_OFFSET = {"face": 0, "left_hand": 468, "pose": 489, "right_hand": 522}
N_LANDMARKS = 543


def read_parquet_member(zf, member):
    """Read one parquet file from the zip into [T, 543, 3], NaN = missing.

    Rows are placed by (frame, type offset + landmark_index) instead of relying
    on the file's row order. On canonical Kaggle files this gives exactly the
    same array as the notebook's simple reshape.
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


def format_top5(top):
    return "  ".join(f"{word}({prob:.3f})" for word, prob in top)


def main():
    ap = argparse.ArgumentParser(description="Golden test for the offline ASL model.")
    ap.add_argument("--limit", type=int, default=None,
                    help="only run the first N samples (for debugging)")
    args = ap.parse_args()

    import keras
    import tensorflow as tf

    print(f"TensorFlow {tf.__version__} | Keras {keras.__version__}")
    print(f"Samples: {SAMPLES_ZIP}")
    print()

    with zipfile.ZipFile(SAMPLES_ZIP) as zf:
        rows = list(csv.DictReader(
            io.StringIO(zf.read("samples.csv").decode("utf-8"))
        ))
        if args.limit is not None:
            rows = rows[:args.limit]

        total = correct1 = correct5 = 0

        for row in rows:
            member = row["file"].strip()
            true_word = row["sign"].strip()

            try:
                raw = read_parquet_member(zf, member)
                probs = predict_sequence(raw)
                top = top_k(probs, k=5)
            except Exception as exc:  # noqa: BLE001
                print(f"{member:55s} true={true_word:12s} ERROR: {exc}")
                total += 1
                continue

            true_index = WORD_TO_INDEX[true_word]
            hit1 = int(int(np.argmax(probs)) == true_index)
            hit5 = int(any(word == true_word for word, _ in top))

            total += 1
            correct1 += hit1
            correct5 += hit5

            print(
                f"{member:55s} true={true_word:12s} T={raw.shape[0]:3d} "
                f"{'OK ' if hit1 else 'MISS'} top5: {format_top5(top)}"
            )

    print()
    if total == 0:
        print("No samples were run.")
        return 1

    top1 = correct1 / total
    top5 = correct5 / total
    print(f"Top-1 accuracy: {correct1}/{total} = {top1:.3f}")
    print(f"Top-5 accuracy: {correct5}/{total} = {top5:.3f}")

    if top1 < 0.5:
        print()
        print("WARNING: accuracy is low for training files.")
        print("Check label order, frame padding, and preprocessing before continuing.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
