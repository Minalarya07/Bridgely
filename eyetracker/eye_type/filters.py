"""Short-window smoothing for noisy iris ratios.

A 5-sample median knocks out single-frame spikes. A One Euro filter then
tracks real gaze shifts without the lag of a long moving average. One Euro
is the filter from Casiez et al., CHI 2012.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


class OneEuroFilter:
    def __init__(self, min_cutoff: float = 0.28, beta: float = 0.004, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev: float | None = None
        self.dx_prev = 0.0
        self.t_prev: float | None = None

    def reset(self) -> None:
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    def __call__(self, x: float, t: float) -> float:
        if self.t_prev is None or self.x_prev is None:
            self.x_prev = x
            self.t_prev = t
            return x
        dt = max(1e-3, t - self.t_prev)
        dx = (x - self.x_prev) / dt
        alpha_d = self._alpha(dt, self.d_cutoff)
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        alpha = self._alpha(dt, cutoff)
        x_hat = alpha * x + (1.0 - alpha) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat

    @staticmethod
    def _alpha(dt: float, cutoff: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)


@dataclass
class SmoothedGaze:
    hx: float
    hy: float
    yaw_proxy: float
    pitch_proxy: float
    confidence: float
    blink: bool
    held: bool = False


class GazeFilter:
    """Median window plus One Euro. Holds the last good point through blinks."""

    def __init__(self, window: int = 15, hold_s: float = 0.28):
        self.window = window
        self.hold_s = hold_s
        self._xs: deque[float] = deque(maxlen=window)
        self._ys: deque[float] = deque(maxlen=window)
        self._euro_x = OneEuroFilter()
        self._euro_y = OneEuroFilter()
        self.last: SmoothedGaze | None = None
        self.last_time = 0.0

    def reset(self) -> None:
        self._xs.clear()
        self._ys.clear()
        self._euro_x.reset()
        self._euro_y.reset()
        self.last = None
        self.last_time = 0.0

    def update(
        self,
        valid: bool,
        hx: float,
        hy: float,
        yaw_proxy: float,
        pitch_proxy: float,
        confidence: float,
        blink: bool,
        now: float,
    ) -> SmoothedGaze | None:
        if not valid:
            if self.last is not None and (now - self.last_time) <= self.hold_s:
                return SmoothedGaze(
                    self.last.hx,
                    self.last.hy,
                    self.last.yaw_proxy,
                    self.last.pitch_proxy,
                    self.last.confidence,
                    blink=True,
                    held=True,
                )
            return None

        self._xs.append(hx)
        self._ys.append(hy)
        mx = _median(list(self._xs))
        my = _median(list(self._ys))
        smoothed = SmoothedGaze(
            hx=self._euro_x(mx, now),
            hy=self._euro_y(my, now),
            yaw_proxy=yaw_proxy,
            pitch_proxy=pitch_proxy,
            confidence=confidence,
            blink=False,
            held=False,
        )
        self.last = smoothed
        self.last_time = now
        return smoothed
