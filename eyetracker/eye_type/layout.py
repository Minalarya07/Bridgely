"""Hierarchical 3×3 keyboard geometry.

Stage 1 is nine letter groups. Stage 2 expands the chosen group into keys
that fill the same area, so each letter is a large target.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

GROUPS = (
    "ABC",
    "DEF",
    "GHI",
    "JKL",
    "MNO",
    "PQR",
    "STU",
    "VWX",
    "YZ.,",
)

CONTROLS = (
    ("back", "Back"),
    ("space", "Space"),
    ("backspace", "Delete"),
    ("undo", "Undo"),
    ("speak", "Speak"),
    ("calibrate", "Calibrate"),
)

SIDEBAR_W = 340


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    def contains(self, px: float, py: float, pad: int = 0) -> bool:
        return (self.x - pad) <= px < (self.x + self.w + pad) and (
            self.y - pad
        ) <= py < (self.y + self.h + pad)

    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2.0, self.y + self.h / 2.0


@dataclass(frozen=True)
class Key:
    id: str
    label: str
    rect: Rect
    kind: str


@dataclass(frozen=True)
class Chrome:
    sidebar: Rect
    text: Rect
    suggestions: Rect
    grid: Rect
    controls: Rect
    status: Rect


def compute_chrome(width: int, height: int, sidebar_w: int = SIDEBAR_W) -> Chrome:
    margin = 12
    sidebar = Rect(0, 0, sidebar_w, height)
    content_x = sidebar_w + margin
    content_w = width - sidebar_w - margin * 2
    text = Rect(content_x, margin, content_w, 58)
    suggestions = Rect(content_x, text.y + text.h + 8, content_w, 56)
    status_h = 24
    control_h = 78
    status = Rect(content_x, height - margin - status_h, content_w, status_h)
    controls = Rect(content_x, status.y - 8 - control_h, content_w, control_h)
    grid_y = suggestions.y + suggestions.h + 8
    grid = Rect(content_x, grid_y, content_w, controls.y - 8 - grid_y)
    return Chrome(sidebar, text, suggestions, grid, controls, status)


def split(area: Rect, cols: int, rows: int, gap: int = 8) -> list[Rect]:
    cell_w = (area.w - gap * (cols - 1)) / cols
    cell_h = (area.h - gap * (rows - 1)) / rows
    rects: list[Rect] = []
    for row in range(rows):
        for col in range(cols):
            rects.append(
                Rect(
                    int(area.x + col * (cell_w + gap)),
                    int(area.y + row * (cell_h + gap)),
                    max(1, int(cell_w)),
                    max(1, int(cell_h)),
                )
            )
    return rects


def letter_shape(count: int) -> tuple[int, int]:
    if count <= 3:
        return count, 1
    if count == 4:
        return 2, 2
    return 3, 2


def build_keys(
    chrome: Chrome,
    screen: str,
    group: str,
    suggestions: list[str],
) -> list[Key]:
    keys: list[Key] = []
    if suggestions:
        for index, (rect, label) in enumerate(zip(split(chrome.suggestions, len(suggestions), 1), suggestions)):
            keys.append(Key(f"suggest:{index}", label, rect, "suggestion"))

    if screen == "letters" and group:
        cols, rows = letter_shape(len(group))
        for rect, ch in zip(split(chrome.grid, cols, rows), group):
            keys.append(Key(f"letter:{ch}", ch, rect, "letter"))
    else:
        for rect, label in zip(split(chrome.grid, 3, 3), GROUPS):
            keys.append(Key(f"region:{label}", label, rect, "region"))

    for rect, (key_id, label) in zip(split(chrome.controls, len(CONTROLS), 1), CONTROLS):
        keys.append(Key(key_id, label, rect, "action"))
    return keys


def hit_test(keys: list[Key], x: float, y: float, sticky_id: str | None = None, pad: int = 16) -> str | None:
    """Prefer the key the user is already dwelling on, with a small pad.

    The pad stops the timer from resetting when noise jitters across a border.
    """
    if sticky_id is not None:
        for key in keys:
            if key.id == sticky_id and key.rect.contains(x, y, pad):
                return sticky_id
    for key in keys:
        if key.rect.contains(x, y):
            return key.id
    return None


def stable_target(keys: list[Key], x: float, y: float, current_id: str | None = None, bias: float = 80) -> str | None:
    """Keep the current key until another key's center is clearly closer.

    Border noise of a few dozen pixels should not move the highlight.
    """
    if not keys:
        return None

    def distance(key: Key) -> float:
        cx, cy = key.rect.center()
        return math.hypot(cx - x, cy - y)

    nearest = min(keys, key=distance)
    current = next((key for key in keys if key.id == current_id), None)
    if current is not None:
        if current.rect.contains(x, y, pad=56):
            return current.id
        if distance(nearest) + bias < distance(current) and nearest.rect.contains(x, y, pad=12):
            return nearest.id
        if distance(current) <= distance(nearest) + bias:
            return current.id
    if nearest.rect.contains(x, y):
        return nearest.id
    if distance(nearest) <= max(nearest.rect.w, nearest.rect.h) * 0.55:
        return nearest.id
    return None
