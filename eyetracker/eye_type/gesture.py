"""Deliberate head shake: look left and right quickly to go back one pane."""

from __future__ import annotations

from collections import deque


class HeadShake:
    def __init__(self, window_s: float = 0.6, cooldown_s: float = 1.1):
        self.window_s = window_s
        self.cooldown_s = cooldown_s
        self._samples: deque[tuple[float, float]] = deque()
        self._cooldown_until = 0.0

    def update(self, yaw: float, now: float) -> bool:
        if now < self._cooldown_until:
            return False
        self._samples.append((now, yaw))
        while self._samples and now - self._samples[0][0] > self.window_s:
            self._samples.popleft()
        if len(self._samples) < 8:
            return False
        yaws = [value for _, value in self._samples]
        ordered = sorted(yaws)
        mid = ordered[len(ordered) // 2]
        peak = max(yaws)
        trough = min(yaws)
        # A shake crosses both sides of the resting pose. A slow turn does not.
        if peak - mid < 0.045 or mid - trough < 0.045 or peak - trough < 0.10:
            return False
        self._cooldown_until = now + self.cooldown_s
        self._samples.clear()
        return True
