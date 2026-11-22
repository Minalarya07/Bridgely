"""Sprint F Checkpoint 2: few-shot calibration for the demo vocab.

For each DEMO_VOCAB word, every saved clip in asl_live/clips/ is run through
the same transforms + model as the live app, and the mean 250-word output
probability vector is stored as that word's prototype:

    .\\venv311\\Scripts\\python.exe -m asl_live.calibrate

This writes asl_live/prototypes.json. No training happens: the model weights
are untouched; we only average its outputs on your own takes.

The helpers at the bottom (load_prototypes, blend_with_prototypes) are shared
by live_app.py and eval_vocab.py: cosine similarity between the live output
and each prototype is renormalised over the vocab and blended with the model
distribution. Everything here is numpy only.
"""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Keep TensorFlow's C++ log noise down before TensorFlow is imported.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Allow both "python -m asl_live.calibrate" and direct execution.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from asl_live import config
from asl_live.capture import apply_live_transforms
from asl_live.labels import NUM_CLASSES
from asl_live.predict import predict_sequence
from asl_live.settings_summary import load_clips

# Prototypes cached after the first load; None means "not tried yet", so a
# missing file warns only once per process instead of once per sign.
_PROTO_CACHE = None
_PROTO_WARNED = False


def cosine(a, b):
    """Cosine similarity of two non-negative vectors (0.0 if either is 0)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if not np.isfinite(denom) or denom <= 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def load_prototypes(path=None):
    """Return {word: 250-float vector} or {} if the file is missing/broken.

    Warns (once) when the file is absent, unreadable, or was recorded under
    different live settings than the ones currently loaded, since prototypes
    only match outputs produced with the same transforms.
    """
    global _PROTO_CACHE, _PROTO_WARNED
    if _PROTO_CACHE is not None:
        return _PROTO_CACHE
    _PROTO_CACHE = {}
    path = Path(path) if path is not None else config.PROTOTYPES_PATH
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        saved = data.get("prototypes", {})
    except (OSError, ValueError, AttributeError):
        if not _PROTO_WARNED:
            print(f"WARNING: no usable prototypes at {path}; "
                  f"run python -m asl_live.calibrate first.")
            _PROTO_WARNED = True
        return _PROTO_CACHE
    if not isinstance(saved, dict):
        return _PROTO_CACHE

    protos = {}
    for word, vec in saved.items():
        arr = np.asarray(vec, dtype=np.float64).reshape(-1)
        if arr.shape == (NUM_CLASSES,) and np.isfinite(arr).all():
            protos[word] = arr
    _PROTO_CACHE = protos

    # Prototypes depend on the transforms; flag a stale file.
    saved_settings = data.get("settings", {}) if isinstance(data, dict) else {}
    mismatch = [
        key for key in ("MIRROR_X", "SWAP_HANDS", "X_SCALE", "FRAME_STRIDE",
                        "RESAMPLE")
        if key in saved_settings and saved_settings[key] != getattr(config, key)
    ]
    if mismatch and not _PROTO_WARNED:
        print(f"WARNING: prototypes were built with different settings "
              f"({', '.join(mismatch)}); re-run python -m asl_live.calibrate.")
        _PROTO_WARNED = True
    return _PROTO_CACHE


def blend_with_prototypes(probs_full, words, base):
    """Blend a restricted vocab distribution with prototype similarities.

    Args:
        probs_full: the raw 250-word probability vector.
        words: demo-vocab words in the same order as base.
        base: restricted (renormalised) vocab distribution to start from.

    Returns:
        The blended vocab distribution: (1 - a) * base + a * sims, where sims
        holds each word's cosine similarity to its prototype, renormalised to
        sum to 1. Words without a prototype get similarity 0. With no usable
        prototypes the base distribution is returned unchanged.
    """
    protos = load_prototypes()
    if not protos:
        return base
    full = np.asarray(probs_full, dtype=np.float64)
    sims = np.array(
        [cosine(full, protos[w]) if w in protos else 0.0 for w in words],
        dtype=np.float64,
    )
    total = float(sims.sum())
    if total > 0:
        sims = sims / total
    else:  # no prototype matched at all: keep the model distribution as-is
        return base
    alpha = float(config.PROTOTYPE_WEIGHT)
    alpha = min(max(alpha, 0.0), 1.0)
    return (1.0 - alpha) * np.asarray(base, dtype=np.float64) + alpha * sims


def main():
    clips = load_clips()
    if not clips:
        print(f"No clips found in {config.CLIPS_DIR}")
        print("Record some first with: python -m asl_live.diagnose_live")
        return 1

    vocab = [w for w in config.DEMO_VOCAB]
    by_word = {w: [] for w in vocab}
    for word, raw, timestamps, _ in clips:
        if word in by_word:
            by_word[word].append((raw, timestamps))

    print("=" * 70)
    print("Sprint F Checkpoint 2: few-shot calibration")
    print(f"Settings: MIRROR_X={config.MIRROR_X} "
          f"SWAP_HANDS={config.SWAP_HANDS} X_SCALE={config.X_SCALE:.3f} "
          f"FRAME_STRIDE={config.FRAME_STRIDE} RESAMPLE={config.RESAMPLE}")
    print("=" * 70)

    prototypes = {}
    counts = {}
    for word in vocab:
        takes = by_word[word]
        if not takes:
            print(f"  {word:<12} no clips -- skipped "
                  f"(record takes with diagnose_live first)")
            continue
        outputs = []
        for raw, timestamps in takes:
            seq = apply_live_transforms(raw, timestamps=timestamps)
            try:
                outputs.append(predict_sequence(seq))
            except Exception as exc:
                print(f"  WARNING: one '{word}' clip could not be scored "
                      f"({exc}); skipped")
        if not outputs:
            print(f"  {word:<12} no scorable clips -- skipped")
            continue
        stacked = np.asarray(outputs, dtype=np.float64)
        proto = stacked.mean(axis=0)
        prototypes[word] = [float(v) for v in proto]
        counts[word] = len(outputs)
        # Mean cosine of each take to its own prototype: 1.0 means every take
        # looks identical to the model; low values mean inconsistent takes.
        self_sim = float(np.mean([cosine(p, proto) for p in stacked]))
        print(f"  {word:<12} {len(outputs):>3} takes  "
              f"mean self-cosine {self_sim:.3f}")

    if not prototypes:
        print("No prototypes built (no scorable DEMO_VOCAB clips).")
        return 1

    data = {
        "prototypes": prototypes,
        "num_clips": counts,
        "words": vocab,
        "settings": {
            "MIRROR_X": config.MIRROR_X,
            "SWAP_HANDS": config.SWAP_HANDS,
            "X_SCALE": config.X_SCALE,
            "FRAME_STRIDE": config.FRAME_STRIDE,
            "RESAMPLE": config.RESAMPLE,
        },
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    with open(config.PROTOTYPES_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f)
    print(f"Saved {len(prototypes)} prototypes "
          f"({sum(counts.values())} clips): {config.PROTOTYPES_PATH}")
    print("Next: python -m asl_live.eval_vocab  (shows whether top-1 improves)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
