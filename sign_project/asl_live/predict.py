"""Single public entry point for offline ASL inference.

The webcam code should only call predict_sequence() / top_k(); it should not
know about Keras, H5 weight files, or the feature layout.

Input contract:
    raw: float32 numpy array with shape [T, 543, 3]
    543 landmarks per frame in this order:
        face 0-467, left_hand 468-488, pose 489-521, right_hand 522-542
    Missing landmarks are NaN.
"""
import numpy as np

from .config import WEIGHTS_PATH
from .labels import INDEX_TO_SIGN, NUM_CLASSES
from .model_def import (
    CHANNELS,
    MAX_LEN,
    PAD,
    POINT_LANDMARKS,
    Preprocess,
    get_transformer_model,
)

_MODEL = None
_PREPROCESS = None


def _load_model():
    """Build the notebook architecture once and load the provided weights."""
    global _MODEL, _PREPROCESS
    if _MODEL is None:
        model = get_transformer_model(
            input_shape=(MAX_LEN, CHANNELS),
            num_classes=NUM_CLASSES,
        )
        model.load_weights(str(WEIGHTS_PATH))
        model.trainable = False
        _MODEL = model
        _PREPROCESS = Preprocess(
            max_len=MAX_LEN,
            point_landmarks=POINT_LANDMARKS,
        )
    return _MODEL, _PREPROCESS


def _filter_nan_frames(raw):
    """Drop frames where every selected landmark is missing (as the notebook does)."""
    selected = raw[:, POINT_LANDMARKS, :]
    keep = ~np.isnan(selected).all(axis=(1, 2))
    return raw[keep]


def predict_sequence(raw):
    """Return 250 class probabilities for one raw landmark sequence.

    Args:
        raw: float32 array [T, 543, 3], NaN means "landmark not detected".

    Returns:
        numpy float32 array of shape [250] containing probabilities.
    """
    import tensorflow as tf

    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 3 or raw.shape[1:] != (543, 3):
        raise ValueError(
            f"raw must have shape [T, 543, 3], got {raw.shape}"
        )
    if raw.shape[0] == 0:
        raise ValueError("raw sequence is empty")

    raw = _filter_nan_frames(raw)
    if raw.shape[0] == 0:
        raise ValueError("no frame contains any selected landmark")

    model, preprocess = _load_model()

    # Preprocess exactly as the notebook: [1, T, 543, 3] -> [1, T, 708].
    x = tf.convert_to_tensor(raw[None, ...], dtype=tf.float32)
    x = preprocess(x)
    x = tf.squeeze(x, axis=0)  # [T, 708]

    # process_data() also replaces infinities after preprocessing.
    x = tf.where(tf.math.is_nan(x), tf.constant(0.0, x.dtype), x)
    x = tf.where(tf.math.is_inf(x), tf.constant(0.0, x.dtype), x)
    x = tf.cast(x, tf.float32)

    # Preprocess already truncated to MAX_LEN; pad the remainder with PAD.
    x = x[:MAX_LEN]
    pad_len = MAX_LEN - tf.shape(x)[0]
    x = tf.pad(x, [[0, pad_len], [0, 0]], constant_values=PAD)
    x = tf.expand_dims(x, 0)  # [1, MAX_LEN, 708]

    logits = model(x, training=False)
    probs = tf.nn.softmax(logits, axis=-1).numpy()[0].astype(np.float32)

    if not np.isfinite(probs).all():
        raise FloatingPointError("model returned non-finite probabilities")
    return probs


def top_k(probs, k=5):
    """Return the top-k (word, probability) pairs, highest first."""
    probs = np.asarray(probs)
    if probs.ndim != 1:
        raise ValueError(f"probs must be 1-D, got shape {probs.shape}")
    k = max(1, min(int(k), probs.shape[0]))
    order = np.argsort(probs)[::-1][:k]
    return [(INDEX_TO_SIGN[int(i)], float(probs[i])) for i in order]


def predict_top_k(raw, k=5):
    """Convenience wrapper: predict_sequence() followed by top_k()."""
    return top_k(predict_sequence(raw), k=k)
