"""Dwell confirmation. Gaze chooses a target; holding still selects it."""

from __future__ import annotations


class DwellSelector:
    def __init__(self, dwell_s: float = 0.9, cooldown_s: float = 0.5, grace_s: float = 0.18):
        self.dwell_s = dwell_s
        self.cooldown_s = cooldown_s
        self.grace_s = grace_s
        self.target: str | None = None
        self.started = 0.0
        self.cooldown_until = 0.0
        self.progress = 0.0
        self._pending: str | None = None
        self._pending_since = 0.0

    def set_dwell(self, dwell_s: float) -> None:
        self.dwell_s = max(0.3, min(2.5, dwell_s))

    def update(self, target_id: str | None, now: float) -> str | None:
        if now < self.cooldown_until:
            self.target = None
            self.progress = 0.0
            self._pending = None
            return None
        if target_id != self.target:
            if self.target is None or self.grace_s <= 0:
                self.target = target_id
                self.started = now
                self.progress = 0.0
                self._pending = None
                return None
            if target_id != self._pending:
                self._pending = target_id
                self._pending_since = now
            elif now - self._pending_since >= self.grace_s:
                self.target = target_id
                self.started = now
                self.progress = 0.0
                self._pending = None
                return None
        else:
            self._pending = None
        if self.target is None:
            self.progress = 0.0
            return None
        elapsed = now - self.started
        self.progress = min(1.0, elapsed / self.dwell_s)
        if elapsed >= self.dwell_s - 1e-6:
            fired = self.target
            self.cooldown_until = now + self.cooldown_s
            self.target = None
            self.progress = 0.0
            self._pending = None
            return fired
        return None
