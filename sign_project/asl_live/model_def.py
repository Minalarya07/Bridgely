"""Model architecture copied from transformer-model-asl.ipynb.

This is the TensorFlow/Keras 3 version. It contains:
  * the landmark selection constants used by Preprocess,
  * the Preprocess layer (normalisation + velocity + acceleration),
  * SmartMasking, ECA, LateDropout, CausalDWConv1D, attention and blocks,
  * SignLanguageTransformer / get_transformer_model.

No training code lives here. The weights are loaded by predict.py.
"""
import numpy as np
import tensorflow as tf

# ---------------------------------------------------------------------------
# Constants from the notebook
# ---------------------------------------------------------------------------
ROWS_PER_FRAME = 543
MAX_LEN = 384
CROP_LEN = MAX_LEN
NUM_CLASSES = 250
PAD = -100.0

# Face landmarks used by the notebook (lips, nose, eyes).
NOSE = [1, 2, 98, 327]
LNOSE = [98]
RNOSE = [327]

LIP = [
    0, 61, 185, 40, 39, 37, 267, 269, 270, 409,
    291, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
]

LLIP = [84, 181, 91, 146, 61, 185, 40, 39, 37, 87, 178, 88, 95, 78, 191, 80, 81, 82]
RLIP = [314, 405, 321, 375, 291, 409, 270, 269, 267, 317, 402, 318, 324, 308, 415, 310, 311, 312]

POSE = [500, 502, 504, 501, 503, 505, 512, 513]
LPOSE = [513, 505, 503, 501]
RPOSE = [512, 504, 502, 500]

REYE = [
    33, 7, 163, 144, 145, 153, 154, 155, 133,
    246, 161, 160, 159, 158, 157, 173,
]
LEYE = [
    263, 249, 390, 373, 374, 380, 381, 382, 362,
    466, 388, 387, 386, 385, 384, 398,
]

# MediaPipe Holistic hand landmark indices in the Kaggle ordering.
LHAND = np.arange(468, 489).tolist()
RHAND = np.arange(522, 543).tolist()

# Order matters: it defines the 118 selected nodes used by Preprocess.
POINT_LANDMARKS = LIP + LHAND + RHAND + NOSE + REYE + LEYE
NUM_NODES = len(POINT_LANDMARKS)
# 6 channels per node = (x, y) x (position, velocity, acceleration).
CHANNELS = 6 * NUM_NODES


# ---------------------------------------------------------------------------
# NaN-safe statistics
# ---------------------------------------------------------------------------
def tf_nan_mean(x, axis=0, keepdims=False):
    """Mean that ignores NaN values."""
    sum_val = tf.reduce_sum(
        tf.where(tf.math.is_nan(x), tf.zeros_like(x), x),
        axis=axis, keepdims=keepdims,
    )
    count_val = tf.reduce_sum(
        tf.where(tf.math.is_nan(x), tf.zeros_like(x), tf.ones_like(x)),
        axis=axis, keepdims=keepdims,
    )
    return sum_val / count_val


def tf_nan_std(x, center=None, axis=0, keepdims=False):
    """Standard deviation that ignores NaN values."""
    if center is None:
        center = tf_nan_mean(x, axis=axis, keepdims=True)
    d = x - center
    return tf.math.sqrt(tf_nan_mean(d * d, axis=axis, keepdims=keepdims))


# ---------------------------------------------------------------------------
# Preprocess: copied from the notebook, including the face index 17 centre
# ---------------------------------------------------------------------------
class Preprocess(tf.keras.layers.Layer):
    """Normalise selected landmarks and append velocity and acceleration."""

    def __init__(self, max_len=MAX_LEN, point_landmarks=POINT_LANDMARKS, **kwargs):
        super().__init__(**kwargs)
        self.max_len = max_len
        self.point_landmarks = point_landmarks

    def call(self, inputs):
        if len(inputs.shape) == 3:
            x = inputs[None, ...]
        else:
            x = inputs

        # Centre on face landmark 17; fall back to 0.5 if it is missing.
        mean = tf_nan_mean(tf.gather(x, [17], axis=2), axis=[1, 2], keepdims=True)
        mean = tf.where(tf.math.is_nan(mean), tf.constant(0.5, x.dtype), mean)

        # Keep only the selected face/hand landmarks.
        x = tf.gather(x, self.point_landmarks, axis=2)  # N, T, P, C
        std = tf_nan_std(x, center=mean, axis=[1, 2], keepdims=True)
        x = (x - mean) / std

        if self.max_len is not None:
            x = x[:, :self.max_len]

        length = tf.shape(x)[1]

        # The notebook uses only x and y (z is noisy).
        x = x[..., :2]

        # First derivative: zero-padded at the end.
        dx = tf.cond(
            tf.shape(x)[1] > 1,
            lambda: tf.pad(x[:, 1:] - x[:, :-1], [[0, 0], [0, 1], [0, 0], [0, 0]]),
            lambda: tf.zeros_like(x),
        )

        # Second derivative (difference over two frames), zero-padded at the end.
        dx2 = tf.cond(
            tf.shape(x)[1] > 2,
            lambda: tf.pad(x[:, 2:] - x[:, :-2], [[0, 0], [0, 2], [0, 0], [0, 0]]),
            lambda: tf.zeros_like(x),
        )

        x = tf.concat([
            tf.reshape(x, (-1, length, 2 * len(self.point_landmarks))),
            tf.reshape(dx, (-1, length, 2 * len(self.point_landmarks))),
            tf.reshape(dx2, (-1, length, 2 * len(self.point_landmarks))),
        ], axis=-1)

        # Replace remaining NaNs with zeros.
        x = tf.where(tf.math.is_nan(x), tf.constant(0.0, x.dtype), x)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            "max_len": self.max_len,
            "point_landmarks": self.point_landmarks,
        })
        return config


# ---------------------------------------------------------------------------
# Custom layers from the notebook
# ---------------------------------------------------------------------------
class SmartMasking(tf.keras.layers.Layer):
    def __init__(self, pad_value=-100.0, **kwargs):
        super().__init__(**kwargs)
        self.pad_value = pad_value
        self.supports_masking = True

    def compute_mask(self, inputs, mask=None):
        is_pad = tf.keras.ops.equal(inputs, self.pad_value)
        is_nan = tf.keras.ops.isnan(inputs)
        invalid = tf.keras.ops.logical_or(is_pad, is_nan)
        return tf.keras.ops.logical_not(tf.keras.ops.all(invalid, axis=-1))

    def call(self, inputs):
        zeros = tf.keras.ops.zeros_like(inputs)
        return tf.keras.ops.where(tf.keras.ops.isnan(inputs), zeros, inputs)


class ECA(tf.keras.layers.Layer):
    def __init__(self, kernel_size=5, **kwargs):
        super().__init__(**kwargs)
        self.supports_masking = True
        self.kernel_size = kernel_size
        self.conv = tf.keras.layers.Conv1D(
            1, kernel_size=kernel_size, strides=1, padding="same", use_bias=False
        )

    def call(self, inputs, mask=None):
        nn = tf.keras.layers.GlobalAveragePooling1D()(inputs, mask=mask)
        nn = tf.expand_dims(nn, -1)
        nn = self.conv(nn)
        nn = tf.squeeze(nn, -1)
        nn = tf.nn.sigmoid(nn)
        nn = nn[:, None, :]
        return inputs * nn


class LateDropout(tf.keras.layers.Layer):
    def __init__(self, rate, noise_shape=None, start_step=0, **kwargs):
        super().__init__(**kwargs)
        self.supports_masking = True
        self.rate = rate
        self.start_step = start_step
        self.dropout = tf.keras.layers.Dropout(rate, noise_shape=noise_shape)

    def build(self, input_shape):
        super().build(input_shape)
        agg = tf.VariableAggregation.ONLY_FIRST_REPLICA
        self._train_counter = tf.Variable(
            0, dtype="int64", aggregation=agg, trainable=False
        )

    def call(self, inputs, training=False):
        x = tf.cond(
            self._train_counter < self.start_step,
            lambda: inputs,
            lambda: self.dropout(inputs, training=training),
        )
        if training:
            self._train_counter.assign_add(1)
        return x


class CausalDWConv1D(tf.keras.layers.Layer):
    def __init__(self, kernel_size=17, dilation_rate=1, use_bias=False,
                 depthwise_initializer="glorot_uniform", name="", **kwargs):
        super().__init__(name=name, **kwargs)
        self.causal_pad = tf.keras.layers.ZeroPadding1D(
            (dilation_rate * (kernel_size - 1), 0), name=name + "_pad"
        )
        self.dw_conv = tf.keras.layers.DepthwiseConv1D(
            kernel_size,
            strides=1,
            dilation_rate=dilation_rate,
            padding="valid",
            use_bias=use_bias,
            depthwise_initializer=depthwise_initializer,
            name=name + "_dwconv",
        )
        self.supports_masking = True

    def compute_mask(self, inputs, mask=None):
        return mask

    def call(self, inputs):
        x = self.causal_pad(inputs)
        x = self.dw_conv(x)
        return x


class MultiHeadSelfAttention(tf.keras.layers.Layer):
    def __init__(self, dim=256, num_heads=4, dropout=0, **kwargs):
        super().__init__(**kwargs)
        self.dim = dim
        self.scale = self.dim ** -0.5
        self.num_heads = num_heads
        self.qkv = tf.keras.layers.Dense(3 * dim, use_bias=False)
        self.drop1 = tf.keras.layers.Dropout(dropout)
        self.proj = tf.keras.layers.Dense(dim, use_bias=False)
        self.supports_masking = True

    def call(self, inputs, mask=None):
        B = tf.shape(inputs)[0]
        S = tf.shape(inputs)[1]
        head_dim = self.dim // self.num_heads

        qkv = self.qkv(inputs)
        qkv = tf.reshape(qkv, (B, S, self.num_heads, 3 * head_dim))
        qkv = tf.transpose(qkv, (0, 2, 1, 3))
        q, k, v = tf.split(qkv, 3, axis=-1)

        attn = tf.matmul(q, k, transpose_b=True) * self.scale

        if mask is not None:
            attn += (1.0 - tf.cast(mask[:, None, None, :], attn.dtype)) * -1e9

        attn = tf.nn.softmax(attn, axis=-1)
        attn = self.drop1(attn)

        x = attn @ v
        x = tf.transpose(x, (0, 2, 1, 3))
        x = tf.reshape(x, (B, S, self.dim))
        x = self.proj(x)
        return x


def Conv1DBlock(channel_size, kernel_size, dilation_rate=1, drop_rate=0.0,
                expand_ratio=2, se_ratio=0.25, activation="swish", name=None):
    if name is None:
        name = str(tf.keras.backend.get_uid("mbblock"))

    def apply(inputs):
        channels_in = tf.keras.backend.int_shape(inputs)[-1]
        channels_expand = channels_in * expand_ratio
        skip = inputs

        x = tf.keras.layers.Dense(
            channels_expand, use_bias=True, activation=activation,
            name=name + "_expand_conv",
        )(inputs)

        x = CausalDWConv1D(
            kernel_size, dilation_rate=dilation_rate,
            use_bias=False, name=name + "_dwconv",
        )(x)

        x = tf.keras.layers.BatchNormalization(momentum=0.95, name=name + "_bn")(x)
        x = ECA()(x)

        x = tf.keras.layers.Dense(
            channel_size, use_bias=True, name=name + "_project_conv"
        )(x)

        if drop_rate > 0:
            x = tf.keras.layers.Dropout(
                drop_rate, noise_shape=(None, 1, 1), name=name + "_drop"
            )(x)

        if channels_in == channel_size:
            x = tf.keras.layers.add([x, skip], name=name + "_add")

        return x

    return apply


def TransformerBlock(dim=256, num_heads=4, expand=4, attn_dropout=0.2,
                     drop_rate=0.2, activation="swish"):
    def apply(inputs):
        x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(inputs)
        x = MultiHeadSelfAttention(
            dim=dim, num_heads=num_heads, dropout=attn_dropout
        )(x)
        x = tf.keras.layers.Dropout(drop_rate, noise_shape=(None, 1, 1))(x)
        x = tf.keras.layers.Add()([inputs, x])
        attn_out = x

        x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(x)
        x = tf.keras.layers.Dense(dim * expand, use_bias=False, activation=activation)(x)
        x = tf.keras.layers.Dense(dim, use_bias=False)(x)
        x = tf.keras.layers.Dropout(drop_rate, noise_shape=(None, 1, 1))(x)
        x = tf.keras.layers.Add()([attn_out, x])
        return x

    return apply


class SignLanguageTransformer:
    def __init__(self, max_len=384, channels=708, num_classes=250, dim=192,
                 pad_value=-100.0, dropout_step=0):
        self.max_len = max_len
        self.channels = channels
        self.num_classes = num_classes
        self.dim = dim
        self.pad_value = pad_value
        self.dropout_step = dropout_step

    def build_model(self):
        inp = tf.keras.Input((self.max_len, self.channels))
        x = SmartMasking(pad_value=self.pad_value)(inp)
        ksize = 17

        x = tf.keras.layers.Dense(self.dim, use_bias=False, name="stem_conv")(x)
        x = tf.keras.layers.BatchNormalization(momentum=0.95, name="stem_bn")(x)

        x = Conv1DBlock(self.dim, ksize, drop_rate=0.2)(x)
        x = Conv1DBlock(self.dim, ksize, drop_rate=0.2)(x)
        x = Conv1DBlock(self.dim, ksize, drop_rate=0.2)(x)
        x = TransformerBlock(self.dim, expand=2)(x)

        x = Conv1DBlock(self.dim, ksize, drop_rate=0.2)(x)
        x = Conv1DBlock(self.dim, ksize, drop_rate=0.2)(x)
        x = Conv1DBlock(self.dim, ksize, drop_rate=0.2)(x)
        x = TransformerBlock(self.dim, expand=2)(x)

        if self.dim >= 384:
            x = Conv1DBlock(self.dim, ksize, drop_rate=0.2)(x)
            x = Conv1DBlock(self.dim, ksize, drop_rate=0.2)(x)
            x = Conv1DBlock(self.dim, ksize, drop_rate=0.2)(x)
            x = TransformerBlock(self.dim, expand=2)(x)

            x = Conv1DBlock(self.dim, ksize, drop_rate=0.2)(x)
            x = Conv1DBlock(self.dim, ksize, drop_rate=0.2)(x)
            x = Conv1DBlock(self.dim, ksize, drop_rate=0.2)(x)
            x = TransformerBlock(self.dim, expand=2)(x)

        x = tf.keras.layers.Dense(self.dim * 2, activation=None, name="top_conv")(x)
        x = tf.keras.layers.GlobalAveragePooling1D()(x)
        x = LateDropout(0.8, start_step=self.dropout_step)(x)
        x = tf.keras.layers.Dense(self.num_classes, name="classifier")(x)

        return tf.keras.Model(inp, x, name="Transformer_Model_ASL")


def get_transformer_model(input_shape=(384, 708), num_classes=250):
    transformer = SignLanguageTransformer(
        max_len=input_shape[0],
        channels=input_shape[1],
        num_classes=num_classes,
    )
    return transformer.build_model()
