"""Summarise the recorded dataset and validate every landmark file.

Usage:
    python data_stats.py

For each sign in config.SIGNS this prints the total number of samples, a
per-person breakdown, and flags signs that are below SAMPLES_PER_SIGN or that
were recorded by only one person. It also loads every .npy file under data/ and
reports files whose shape is not (SEQ_LEN, FEATURE_DIM) or that contain NaN.
"""
from collections import defaultdict
from pathlib import Path

import numpy as np

from config import DATA_DIR, SAMPLES_PER_SIGN, SEQ_LEN, SIGNS
from landmarks import FEATURE_DIM

EXPECTED_SHAPE = (SEQ_LEN, FEATURE_DIM)


def person_from_path(path):
    """data/<sign>/<person>_<timestamp>.npy -> <person>."""
    stem = path.stem
    return stem.rsplit("_", 1)[0] if "_" in stem else stem


def validate_files():
    """Return (checked_count, list_of_(path, reason)) for every .npy file."""
    checked = 0
    invalid = []
    if not DATA_DIR.exists():
        return checked, invalid

    for path in sorted(DATA_DIR.rglob("*.npy")):
        checked += 1
        issues = []
        try:
            arr = np.load(path, allow_pickle=False)
        except Exception as exc:  # noqa: BLE001
            invalid.append((path, f"could not load: {exc}"))
            continue

        if arr.shape != EXPECTED_SHAPE:
            issues.append(f"shape {arr.shape}, expected {EXPECTED_SHAPE}")
        if np.issubdtype(arr.dtype, np.number) and np.isnan(arr).any():
            issues.append(f"contains {int(np.isnan(arr).sum())} NaN value(s)")
        if issues:
            invalid.append((path, "; ".join(issues)))

    return checked, invalid


def main():
    print(f"Data directory: {DATA_DIR}")
    print(f"Expected sample shape: {EXPECTED_SHAPE[0]} frames x {EXPECTED_SHAPE[1]} features")
    print(f"Target samples per sign: {SAMPLES_PER_SIGN}")
    print()

    if not DATA_DIR.exists():
        print("No data/ directory yet. Record some samples first.")
        return 0

    sign_dirs = sorted(p for p in DATA_DIR.iterdir() if p.is_dir())
    extra_dirs = [p for p in sign_dirs if p.name not in SIGNS]
    flagged = 0

    for sign in SIGNS:
        sign_dir = DATA_DIR / sign
        files = sorted(sign_dir.rglob("*.npy")) if sign_dir.exists() else []
        by_person = defaultdict(list)
        for path in files:
            by_person[person_from_path(path)].append(path)

        people = sorted(by_person)
        total = len(files)
        print(f"{sign}: {total} sample(s) from {len(people)} person(s)")
        for person in people:
            print(f"  {person}: {len(by_person[person])}")

        flags = []
        if total < SAMPLES_PER_SIGN:
            flags.append(f"below target ({total}/{SAMPLES_PER_SIGN})")
        if len(people) < 2:
            flags.append("only one person" if len(people) == 1 else "no samples")
        if flags:
            flagged += 1
            print(f"  FLAG: {', '.join(flags)}")
        print()

    if extra_dirs:
        print("Folders under data/ that are not in config.SIGNS:")
        for path in extra_dirs:
            count = len(list(path.rglob("*.npy")))
            print(f"  {path.name}: {count} sample(s)")
        print()

    checked, invalid = validate_files()
    print(f"Checked {checked} .npy file(s).")
    if invalid:
        print(f"INVALID FILES: {len(invalid)}")
        for path, reason in invalid:
            print(f"  {path}: {reason}")
    else:
        print("All .npy files have the expected shape and contain no NaN values.")

    if flagged:
        print(f"\n{flagged} sign(s) need more data or a second person.")
    return 1 if invalid else 0


if __name__ == "__main__":
    raise SystemExit(main())
