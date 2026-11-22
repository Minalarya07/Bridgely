"""Sprint F: score the demo vocab on saved webcam clips.

Uses the saved live settings (asl_live/live_settings.json, loaded by
config.py): every clip in asl_live/clips/ goes through the same
apply_live_transforms() + predict_sequence() path as live_app.py.

For each clip the views are reported:
  * unrestricted: argmax over all 250 words (raw softmax confidence),
  * restricted:   argmax over DEMO_VOCAB only, renormalised to sum to 1
    (exactly the live_app.py decision when RESTRICT_TO_VOCAB is True),
  * prototype (+proto columns, only when asl_live/prototypes.json exists):
    the restricted distribution blended with prototype cosine similarity,
    exactly the live_app.py decision when USE_PROTOTYPES is True.

Per true word the table shows clip count, top-1 accuracy and mean top-1
confidence, plus the accept rate under the live gates
(per-word threshold + MARGIN_THRESHOLD) and the most common wrong word
(restricted view) for failing words. A final verdict line says whether the
prototypes improve restricted top-1.

Usage (from the project root):
    .\\venv311\\Scripts\\python.exe -m asl_live.eval_vocab
"""
import os
import sys
from collections import Counter
from pathlib import Path

# Keep TensorFlow's C++ log noise down before TensorFlow is imported.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Allow both "python -m asl_live.eval_vocab" and direct execution.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from asl_live import config
from asl_live.capture import apply_live_transforms
from asl_live.labels import INDEX_TO_SIGN, WORD_TO_INDEX
from asl_live.predict import predict_sequence
from asl_live.settings_summary import load_clips


def _restricted(probs):
    """Return (words, renorm_probs) over DEMO_VOCAB only.

    Mirrors live_app.decide_word(): slice the model probabilities to the
    demo-vocab indices and renormalise them to sum to 1.
    """
    words = [w for w in config.DEMO_VOCAB if w in WORD_TO_INDEX]
    idx = [WORD_TO_INDEX[w] for w in words]
    sub = np.asarray(probs, dtype=np.float64)[idx]
    total = float(sub.sum())
    if total > 0:
        sub = sub / total
    return words, sub


def main():
    clips = load_clips()
    if not clips:
        print(f"No clips found in {config.CLIPS_DIR}")
        print("Record some first with: python -m asl_live.diagnose_live")
        return 1

    print("=" * 70)
    print("Sprint F Checkpoint 1: vocab eval on saved clips")
    print(f"Settings: MIRROR_X={config.MIRROR_X} "
          f"SWAP_HANDS={config.SWAP_HANDS} X_SCALE={config.X_SCALE:.3f} "
          f"FRAME_STRIDE={config.FRAME_STRIDE} RESAMPLE={config.RESAMPLE}")
    print(f"Decision: RESTRICT_TO_VOCAB={config.RESTRICT_TO_VOCAB} "
          f"CONFIDENCE_THRESHOLD={config.CONFIDENCE_THRESHOLD:.2f} "
          f"MARGIN_THRESHOLD={config.MARGIN_THRESHOLD:.2f} "
          f"PER_WORD={config.PER_WORD_THRESHOLDS or 'none'}")
    print(f"Clips: {len(clips)}")
    print("=" * 70)

    # Prototype view (Checkpoint 2): only when calibrate.py has been run.
    # load_prototypes() warns by itself when the file is missing or stale.
    from asl_live.calibrate import blend_with_prototypes, load_prototypes
    protos = load_prototypes()
    use_proto = bool(protos)
    if use_proto:
        print(f"Prototypes: {len(protos)} loaded "
              f"({', '.join(sorted(protos))}); +proto columns compare the "
              f"blended decision (weight {config.PROTOTYPE_WEIGHT:.2f})")
    else:
        print("Prototypes: none -- run python -m asl_live.calibrate first")

    # Per true word: hits and confidences for each view, plus wrong words.
    stats = {}
    overall = {"n": 0, "hits_unr": 0, "hits_res": 0, "hits_pro": 0,
               "accepted": 0, "accepted_pro": 0,
               "conf_unr": 0.0, "conf_res": 0.0}
    for word, raw, timestamps, name in clips:
        seq = apply_live_transforms(raw, timestamps=timestamps)
        try:
            probs = predict_sequence(seq)
        except Exception as exc:
            print(f"WARNING: {name} could not be scored ({exc})")
            probs = None

        s = stats.setdefault(word, {
            "n": 0, "hits_unr": 0, "hits_res": 0, "hits_pro": 0,
            "accepted": 0, "accepted_pro": 0,
            "conf_unr": 0.0, "conf_res": 0.0, "wrong": Counter(),
        })
        s["n"] += 1
        overall["n"] += 1
        if probs is None:
            s["wrong"]["<error>"] += 1
            continue

        # Unrestricted view: argmax over all 250 words.
        top_unr = int(np.argmax(probs))
        conf_unr = float(probs[top_unr])
        word_unr = INDEX_TO_SIGN[top_unr]

        # Restricted view: argmax over DEMO_VOCAB, renormalised (live rule).
        vocab_words, sub = _restricted(probs)
        order = np.argsort(sub)[::-1]
        word_res = vocab_words[int(order[0])]
        conf_res = float(sub[int(order[0])])
        margin = (float(sub[int(order[0])] - sub[int(order[1])])
                  if len(order) >= 2 else conf_res)
        threshold = float(
            config.PER_WORD_THRESHOLDS.get(word_res,
                                           config.CONFIDENCE_THRESHOLD)
        )
        accepted = conf_res >= threshold and margin >= config.MARGIN_THRESHOLD

        # Prototype view: same gates on the blended distribution.
        word_pro, accepted_pro = None, False
        if use_proto:
            combined = blend_with_prototypes(probs, vocab_words, sub)
            porder = np.argsort(combined)[::-1]
            word_pro = vocab_words[int(porder[0])]
            conf_pro = float(combined[int(porder[0])])
            margin_pro = (float(combined[int(porder[0])]
                                - combined[int(porder[1])])
                          if len(porder) >= 2 else conf_pro)
            threshold_pro = float(
                config.PER_WORD_THRESHOLDS.get(word_pro,
                                               config.CONFIDENCE_THRESHOLD)
            )
            accepted_pro = (conf_pro >= threshold_pro
                            and margin_pro >= config.MARGIN_THRESHOLD)

        if word_unr == word:
            s["hits_unr"] += 1
            overall["hits_unr"] += 1
        if word_res == word:
            s["hits_res"] += 1
            overall["hits_res"] += 1
        else:
            s["wrong"][word_res] += 1
        if word_res == word and accepted:
            s["accepted"] += 1
            overall["accepted"] += 1
        if use_proto and word_pro == word:
            s["hits_pro"] += 1
            overall["hits_pro"] += 1
            if accepted_pro:
                s["accepted_pro"] += 1
                overall["accepted_pro"] += 1
        s["conf_unr"] += conf_unr
        s["conf_res"] += conf_res
        overall["conf_unr"] += conf_unr
        overall["conf_res"] += conf_res

    print()
    print(f"  {'word':<12} {'n':>3} {'top1_unr':>8} {'top1_res':>8} "
          + (f"{'top1_pro':>8} " if use_proto else "")
          + f"{'conf_unr':>9} {'conf_res':>9} {'accept':>7}  "
            f"common wrong (res)")
    print("  " + "-" * 78)
    for word in sorted(stats):
        s = stats[word]
        n = s["n"]
        top1_unr = s["hits_unr"] / n
        top1_res = s["hits_res"] / n
        mean_unr = s["conf_unr"] / n
        mean_res = s["conf_res"] / n
        accept = s["accepted"] / n
        if s["wrong"]:
            bad, count = s["wrong"].most_common(1)[0]
            wrong_txt = f"{bad} x{count}" if top1_res < 1.0 else "--"
        else:
            wrong_txt = "--"
        flag = "  <-- failing" if top1_res < 1.0 else ""
        if use_proto and s["hits_pro"] > s["hits_res"]:
            flag += "  <-- prototypes fix this word"
        proto_txt = (f"{s['hits_pro'] / n:>8.2f} "
                     if use_proto else "")
        print(f"  {word:<12} {n:>3} {top1_unr:>8.2f} {top1_res:>8.2f} "
              f"{proto_txt}"
              f"{mean_unr:>9.3f} {mean_res:>9.3f} {accept:>7.2f}  "
              f"{wrong_txt}{flag}")

    n = overall["n"]
    print("  " + "-" * 78)
    proto_overall = (f"{overall['hits_pro'] / n:>8.2f} "
                     if use_proto else "")
    print(f"  {'OVERALL':<12} {n:>3} "
          f"{overall['hits_unr'] / n:>8.2f} {overall['hits_res'] / n:>8.2f} "
          f"{proto_overall}"
          f"{overall['conf_unr'] / n:>9.3f} {overall['conf_res'] / n:>9.3f} "
          f"{overall['accepted'] / n:>7.2f}")
    print()
    print("top1 = argmax correct | conf = mean top-1 confidence | "
          "accept = restricted top-1 that also passes the live gates "
          "(per-word threshold + margin).")
    if use_proto:
        base = overall["hits_res"] / n
        with_proto = overall["hits_pro"] / n
        delta = with_proto - base
        verdict = ("IMPROVES" if delta > 0 else
                   "no change" if delta == 0 else "HURTS")
        print(f"Prototype verdict: restricted top-1 {base:.2f} -> {with_proto:.2f} "
              f"({delta:+.2f}) -- prototypes {verdict} top-1; "
              f"accept {overall['accepted'] / n:.2f} -> "
              f"{overall['accepted_pro'] / n:.2f} under the live gates.")
        if delta > 0:
            print("To use live: set USE_PROTOTYPES = True in config.py and "
                  "restart live_app.")
    else:
        print("Tune per word: add low-confidence words to PER_WORD_THRESHOLDS in "
              "config.py, or lower MARGIN_THRESHOLD if correct signs show a "
              "small top1-top2 gap.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
