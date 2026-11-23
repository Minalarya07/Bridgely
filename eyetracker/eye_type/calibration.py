"""Map iris ratios onto the keyboard without a fragile 2D affine fit.

Webcam iris movement is only a few hundredths of the eye width. A model that
mixes horizontal and vertical noise turns that into hundreds of pixels of
error. This mapper keeps the axes separate, clamps the result, and can name
the nearest calibrated key directly.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from eye_type.layout import build_keys, compute_chrome


class CalibrationError(Exception):
    pass


@dataclass
class GazeObservation:
    hx: float
    hy: float
    yaw_proxy: float = 0.0
    pitch_proxy: float = 0.0


@dataclass
class ScreenPoint:
    name: str
    nx: float
    ny: float


@dataclass
class ErrorReport:
    mean_px: float
    worst_px: float
    mean_diag: float
    worst_diag: float
    diagonal: float
    quality: str
    zone_hits: int = 0
    zone_total: int = 0
    frame_accuracy: float = 0.0
    passed: bool = False

    def summary(self) -> str:
        zone = ""
        if self.zone_total:
            zone = f" Right key on {self.zone_hits}/{self.zone_total} checks."
        return (
            f"Mean error {self.mean_px:.0f}px ({self.mean_diag * 100:.1f}% of diagonal)."
            f"{zone} {self.quality.capitalize()} for large keys."
        )


def quality_label(mean_diag: float, zone_hits: int = 0, zone_total: int = 0) -> str:
    if zone_total:
        frac = zone_hits / zone_total
        if frac >= 0.99 and mean_diag < 0.14:
            return "good"
        if frac >= 0.75:
            return "usable"
        return "poor"
    if mean_diag < 0.08:
        return "good"
    if mean_diag < 0.12:
        return "usable"
    return "poor"


def screen_errors(
    pairs: list[tuple[tuple[float, float], tuple[float, float]]],
    width: int,
    height: int,
    zone_hits: int = 0,
    zone_total: int = 0,
    frame_accuracy: float = 0.0,
) -> ErrorReport:
    """pairs are ((predicted nx, ny), (target nx, ny))."""
    if not pairs:
        raise CalibrationError("No validation samples.")
    diagonal = math.hypot(width, height)
    distances = [
        math.hypot((px - tx) * width, (py - ty) * height)
        for (px, py), (tx, ty) in pairs
    ]
    mean_px = sum(distances) / len(distances)
    worst_px = max(distances)
    mean_diag = mean_px / diagonal
    return ErrorReport(
        mean_px=mean_px,
        worst_px=worst_px,
        mean_diag=mean_diag,
        worst_diag=worst_px / diagonal,
        diagonal=diagonal,
        quality=quality_label(mean_diag, zone_hits, zone_total),
        zone_hits=zone_hits,
        zone_total=zone_total,
        frame_accuracy=frame_accuracy,
        passed=zone_total > 0 and zone_hits == zone_total and mean_diag < 0.14,
    )


def keyboard_targets(width: int, height: int, sidebar_w: int = 0) -> list[ScreenPoint]:
    """One target at the center of each of the nine letter groups.

    The center key is first so calibration starts somewhere easy to hold.
    `sidebar_w` is unused; the keyboard layout already reserves that column.
    """
    del sidebar_w
    chrome = compute_chrome(width, height)
    regions = [key for key in build_keys(chrome, "regions", "", []) if key.kind == "region"]
    ordered = [regions[4], *regions[:4], *regions[5:]]
    points = []
    for key in ordered:
        cx, cy = key.rect.center()
        points.append(ScreenPoint(key.id, cx / width, cy / height))
    return points


def validation_targets(width: int, height: int, sidebar_w: int) -> list[ScreenPoint]:
    """Four inner targets that are not the calibration points."""
    x0 = sidebar_w + 48
    x1 = width - 48
    y0 = 140
    y1 = height - 140

    def mix(a: float, b: float, t: float) -> float:
        return a + (b - a) * t

    raw = [
        ("Upper left", mix(x0, x1, 0.32), mix(y0, y1, 0.32)),
        ("Upper right", mix(x0, x1, 0.68), mix(y0, y1, 0.32)),
        ("Lower left", mix(x0, x1, 0.32), mix(y0, y1, 0.68)),
        ("Lower right", mix(x0, x1, 0.68), mix(y0, y1, 0.68)),
    ]
    return [ScreenPoint(name, x / width, y / height) for name, x, y in raw]


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _piecewise(value: float, knots: list[tuple[float, float]]) -> float:
    """Map one iris axis to one screen axis. Knots are (feature, screen)."""
    if not knots:
        return 0.5
    knots = sorted(knots)
    if len(knots) == 1:
        return knots[0][1]
    if value <= knots[0][0]:
        (f0, s0), (f1, s1) = knots[0], knots[1]
        return _extrapolate(value, f0, s0, f1, s1)
    if value >= knots[-1][0]:
        (f0, s0), (f1, s1) = knots[-2], knots[-1]
        return _extrapolate(value, f1, s1, f0, s0)
    for (f0, s0), (f1, s1) in zip(knots, knots[1:]):
        if f0 <= value <= f1 and abs(f1 - f0) > 1e-8:
            t = (value - f0) / (f1 - f0)
            return s0 + t * (s1 - s0)
    return knots[-1][1]


def _extrapolate(value: float, f0: float, s0: float, f1: float, s1: float) -> float:
    span = f0 - f1
    if abs(span) < 1e-8:
        return s0
    slope = (s0 - s1) / span
    extra = (value - f0) * slope
    limit = abs(s0 - s1) * 1.15
    extra = max(-limit, min(limit, extra))
    return min(0.98, max(0.02, s0 + extra))


@dataclass
class _Anchor:
    name: str
    nx: float
    ny: float
    hx: float
    hy: float


@dataclass
class Calibration:
    min_samples: int = 12
    samples: dict[str, list[GazeObservation]] = field(default_factory=dict)
    head_baseline: tuple[float, float] | None = None
    _anchors: list[_Anchor] = field(default_factory=list)
    _x_knots: list[tuple[float, float]] = field(default_factory=list)
    _y_knots: list[tuple[float, float]] = field(default_factory=list)
    _ready: bool = False
    span_x: float = 0.0
    span_y: float = 0.0
    _wx: np.ndarray | None = None
    _wy: np.ndarray | None = None
    _feature_mean: np.ndarray | None = None
    _feature_scale: np.ndarray | None = None
    trained_points: int = 0
    trained_frames: int = 0
    bias_hx: float = 0.0
    bias_hy: float = 0.0
    saved_quality: str = ""
    _mlp: object | None = None

    def clear(self) -> None:
        self.samples.clear()
        self.head_baseline = None
        self._anchors.clear()
        self._x_knots.clear()
        self._y_knots.clear()
        self._ready = False
        self.span_x = 0.0
        self.span_y = 0.0
        self._wx = None
        self._wy = None
        self._feature_mean = None
        self._feature_scale = None
        self.trained_points = 0
        self.trained_frames = 0
        self.bias_hx = 0.0
        self.bias_hy = 0.0
        self.saved_quality = ""
        self._mlp = None

    @property
    def ready(self) -> bool:
        return self._ready

    def add(self, point: ScreenPoint, observations: list[GazeObservation]) -> None:
        if len(observations) < self.min_samples:
            raise CalibrationError(
                f"{point.name} needs at least {self.min_samples} samples, got {len(observations)}."
            )
        self.samples[point.name] = list(observations)

    def fit(self, points: list[ScreenPoint]) -> None:
        anchors: list[_Anchor] = []
        for point in points:
            obs = self.samples.get(point.name)
            if not obs:
                raise CalibrationError(f"Missing samples for {point.name}.")
            anchors.append(
                _Anchor(
                    name=point.name,
                    nx=point.nx,
                    ny=point.ny,
                    hx=_median([item.hx for item in obs]),
                    hy=_median([item.hy for item in obs]),
                )
            )
        self.span_x = max(item.hx for item in anchors) - min(item.hx for item in anchors)
        self.span_y = max(item.hy for item in anchors) - min(item.hy for item in anchors)
        if self.span_x < 0.008 and self.span_y < 0.008:
            raise CalibrationError(
                "Gaze barely changed between targets. Sit closer, keep your head still, "
                "and look at each dot with your eyes."
            )
        self._x_knots = _knots_from_anchors(anchors, "hx", "nx")
        self._y_knots = _knots_from_anchors(anchors, "hy", "ny")
        self._anchors = anchors
        center = self.samples.get("Center") or self.samples.get(points[0].name)
        if center:
            self.head_baseline = (
                _median([item.yaw_proxy for item in center]),
                _median([item.pitch_proxy for item in center]),
            )
        self._ready = True

    def train(self, points: list[ScreenPoint]) -> None:
        """Fit the stable axis map, then a small ridge regression on one median per dot."""
        self.fit(points)
        rows = []
        target_x = []
        target_y = []
        by_name = {point.name: point for point in points}
        for name, observations in self.samples.items():
            point = by_name.get(name)
            if point is None or not observations:
                continue
            rows.append(
                [
                    _median([item.hx for item in observations]),
                    _median([item.hy for item in observations]),
                    _median([item.yaw_proxy for item in observations]),
                    _median([item.pitch_proxy for item in observations]),
                ]
            )
            target_x.append(point.nx)
            target_y.append(point.ny)
        self.trained_points = len(rows)
        self.trained_frames = sum(len(self.samples.get(point.name, [])) for point in points)
        self._mlp = None
        if len(rows) < 4:
            return
        features = np.asarray(rows, dtype=float)
        mean = features.mean(axis=0)
        scale = features.std(axis=0)
        scale[scale < 1e-6] = 1.0
        scaled = (features - mean) / scale
        design = np.column_stack([scaled, np.ones(len(scaled))])
        self._feature_mean = mean
        self._feature_scale = scale
        self._wx = _ridge(design, np.asarray(target_x, dtype=float), alpha=0.4)
        self._wy = _ridge(design, np.asarray(target_y, dtype=float), alpha=0.4)

    def predict(self, hx: float, hy: float, yaw: float = 0.0, pitch: float = 0.0) -> tuple[float, float]:
        hx -= self.bias_hx
        hy -= self.bias_hy
        base_x, base_y = self.map_ratio(hx, hy)
        if self._wx is None or self._wy is None or self._feature_mean is None or self._feature_scale is None:
            return base_x, base_y
        raw = np.array([hx, hy, yaw, pitch], dtype=float)
        scaled = (raw - self._feature_mean) / self._feature_scale
        design = np.append(scaled, 1.0)
        ridge_x = float(design @ self._wx)
        ridge_y = float(design @ self._wy)
        x = 0.75 * base_x + 0.25 * ridge_x
        y = 0.75 * base_y + 0.25 * ridge_y
        return min(0.98, max(0.02, x)), min(0.98, max(0.02, y))

    def center_feature(self) -> tuple[float, float] | None:
        for anchor in self._anchors:
            if anchor.name == "Center":
                return anchor.hx, anchor.hy
        return None

    def save(self, path: Path, quality: str) -> None:
        if not self._ready:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "quality": quality,
            "anchors": [anchor.__dict__ for anchor in self._anchors],
            "x_knots": self._x_knots,
            "y_knots": self._y_knots,
            "wx": None if self._wx is None else self._wx.tolist(),
            "wy": None if self._wy is None else self._wy.tolist(),
            "mean": None if self._feature_mean is None else self._feature_mean.tolist(),
            "scale": None if self._feature_scale is None else self._feature_scale.tolist(),
            "span_x": self.span_x,
            "span_y": self.span_y,
            "head_baseline": self.head_baseline,
            "trained_points": self.trained_points,
            "trained_frames": self.trained_frames,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Calibration | None":
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("quality") == "poor":
            return None
        cal = cls()
        cal._anchors = [_Anchor(**anchor) for anchor in payload["anchors"]]
        cal._x_knots = [tuple(knot) for knot in payload["x_knots"]]
        cal._y_knots = [tuple(knot) for knot in payload["y_knots"]]
        cal._wx = None if payload["wx"] is None else np.asarray(payload["wx"], dtype=float)
        cal._wy = None if payload["wy"] is None else np.asarray(payload["wy"], dtype=float)
        cal._feature_mean = None if payload["mean"] is None else np.asarray(payload["mean"], dtype=float)
        cal._feature_scale = None if payload["scale"] is None else np.asarray(payload["scale"], dtype=float)
        cal.span_x = float(payload["span_x"])
        cal.span_y = float(payload["span_y"])
        baseline = payload.get("head_baseline")
        cal.head_baseline = None if baseline is None else (float(baseline[0]), float(baseline[1]))
        cal.trained_points = int(payload["trained_points"])
        cal.trained_frames = int(payload["trained_frames"])
        cal.saved_quality = str(payload.get("quality", ""))
        cal._ready = True
        return cal

    def map_ratio(self, hx: float, hy: float) -> tuple[float, float]:
        if not self._ready:
            raise CalibrationError("Calibration has not been fit.")
        return _piecewise(hx, self._x_knots), _piecewise(hy, self._y_knots)

    def map_pixels(self, hx: float, hy: float, width: int, height: int) -> tuple[float, float]:
        nx, ny = self.map_ratio(hx, hy)
        return nx * width, ny * height

    def nearest_zone(self, hx: float, hy: float, prefer: str | None = None) -> str | None:
        """Name of the calibrated key this gaze is closest to."""
        if not self._anchors:
            return None
        span_x = max(self.span_x, 0.01)
        span_y = max(self.span_y, 0.01)
        ranked: list[tuple[float, str]] = []
        for anchor in self._anchors:
            distance = ((hx - anchor.hx) / span_x) ** 2 + ((hy - anchor.hy) / span_y) ** 2
            ranked.append((distance, anchor.name))
        ranked.sort()
        best_distance, best_name = ranked[0]
        if prefer:
            preferred = next((distance for distance, name in ranked if name == prefer), None)
            if preferred is not None and preferred <= best_distance * 1.45:
                return prefer
        return best_name

    def nearest_screen_anchor(self, nx: float, ny: float) -> str | None:
        if not self._anchors:
            return None
        best = min(self._anchors, key=lambda anchor: (anchor.nx - nx) ** 2 + (anchor.ny - ny) ** 2)
        return best.name

    def snapped_ratio(self, hx: float, hy: float) -> tuple[float, float]:
        """Screen position of the nearest column and row, for stable key hits."""
        if not self._ready:
            raise CalibrationError("Calibration has not been fit.")
        return _nearest_screen(hx, self._x_knots), _nearest_screen(hy, self._y_knots)

    def outside_grid(self, hy: float) -> bool:
        """True when the user is looking past the top or bottom key row."""
        if len(self._y_knots) < 2:
            return False
        knots = sorted(self._y_knots)
        span = knots[-1][0] - knots[0][0]
        if abs(span) < 1e-4:
            return False
        t = (hy - knots[0][0]) / span
        return t < -0.28 or t > 1.28

    def anchor_pixels(self, name: str, width: int, height: int) -> tuple[float, float] | None:
        for anchor in self._anchors:
            if anchor.name == name:
                return anchor.nx * width, anchor.ny * height
        return None

    def head_drift(self, yaw_proxy: float, pitch_proxy: float) -> tuple[bool, bool]:
        """Return (warn, pause). Pause means the head has moved enough to drop selection."""
        if self.head_baseline is None:
            extreme = abs(yaw_proxy) > 0.22
            return extreme, extreme
        base_yaw, base_pitch = self.head_baseline
        dyaw = abs(yaw_proxy - base_yaw)
        dpitch = abs(pitch_proxy - base_pitch)
        warn = dyaw > 0.07 or dpitch > 0.05
        pause = dyaw > 0.13 or dpitch > 0.09
        return warn, pause


def _knots_from_anchors(anchors: list[_Anchor], feature: str, screen: str) -> list[tuple[float, float]]:
    coords = [getattr(anchor, screen) for anchor in anchors]
    low, high = min(coords), max(coords)
    span = high - low or 1.0
    buckets: list[list[_Anchor]] = [[], [], []]
    for anchor in anchors:
        t = (getattr(anchor, screen) - low) / span
        index = 0 if t < 0.34 else 2 if t > 0.66 else 1
        buckets[index].append(anchor)
    knots = []
    for bucket in buckets:
        if not bucket:
            continue
        knots.append(
            (
                _median([getattr(anchor, feature) for anchor in bucket]),
                _median([getattr(anchor, screen) for anchor in bucket]),
            )
        )
    return knots


def _nearest_screen(value: float, knots: list[tuple[float, float]]) -> float:
    if not knots:
        return 0.5
    feature, screen = min(knots, key=lambda knot: abs(knot[0] - value))
    del feature
    return screen


def _feature_row(hx: float, hy: float, yaw: float, pitch: float) -> np.ndarray:
    return np.array(
        [hx, hy, yaw, pitch, hx * hy, hx * hx, hy * hy, hx * yaw, hy * pitch],
        dtype=float,
    )


def extra_points(width: int, height: int, index: int) -> list[ScreenPoint]:
    """More training dots after the first three rounds, with names that do not collide."""
    spots = (
        (0.22, 0.50),
        (0.78, 0.50),
        (0.50, 0.22),
        (0.50, 0.78),
        (0.30, 0.30),
        (0.70, 0.30),
        (0.30, 0.70),
        (0.70, 0.70),
    )
    start = (index * 4) % len(spots)
    chosen = [spots[(start + offset) % len(spots)] for offset in range(4)]
    return [
        _content_point(width, height, f"Extra {index}-{number}", fx, fy)
        for number, (fx, fy) in enumerate(chosen)
    ]


def _content_point(width: int, height: int, name: str, fx: float, fy: float) -> ScreenPoint:
    grid = compute_chrome(width, height).grid
    return ScreenPoint(name, (grid.x + grid.w * fx) / width, (grid.y + grid.h * fy) / height)


def calibration_rounds(width: int, height: int) -> tuple[list[list[ScreenPoint]], list[ScreenPoint]]:
    """Three training rounds, then the same four check dots after each round."""
    point = lambda name, fx, fy: _content_point(width, height, name, fx, fy)
    rounds = [
        [
            point("Center", 0.50, 0.50),
            point("Left", 0.08, 0.50),
            point("Right", 0.92, 0.50),
            point("Top", 0.50, 0.08),
            point("Bottom", 0.50, 0.92),
        ],
        [
            point("Corner TL", 0.08, 0.12),
            point("Corner TR", 0.92, 0.12),
            point("Corner BL", 0.08, 0.88),
            point("Corner BR", 0.92, 0.88),
        ],
        [
            point("Mid TL", 0.28, 0.28),
            point("Mid TR", 0.72, 0.28),
            point("Mid BL", 0.28, 0.72),
            point("Mid BR", 0.72, 0.72),
        ],
    ]
    checks = [
        point("Check TL", 0.16, 0.16),
        point("Check TR", 0.84, 0.16),
        point("Check BL", 0.16, 0.84),
        point("Check BR", 0.84, 0.84),
    ]
    return rounds, checks


def same_keyboard_cell(
    predicted: tuple[float, float],
    target: tuple[float, float],
    width: int,
    height: int,
) -> bool:
    """True when both points fall in the same 3×3 keyboard cell."""
    grid = compute_chrome(width, height).grid

    def cell(nx: float, ny: float) -> tuple[int, int] | None:
        fx = (nx * width - grid.x) / grid.w
        fy = (ny * height - grid.y) / grid.h
        if fx < -0.05 or fx > 1.05 or fy < -0.05 or fy > 1.05:
            return None
        fx = min(0.999, max(0.0, fx))
        fy = min(0.999, max(0.0, fy))
        return int(fy * 3), int(fx * 3)

    return cell(*predicted) == cell(*target) and cell(*predicted) is not None


def _ridge(features: np.ndarray, target: np.ndarray, alpha: float) -> np.ndarray:
    penalty = np.eye(features.shape[1]) * alpha
    penalty[-1, -1] = 0.0
    return np.linalg.solve(features.T @ features + penalty, features.T @ target)
