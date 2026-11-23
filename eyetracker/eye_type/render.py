"""OpenCV drawing for the keyboard, calibration, and camera preview."""

from __future__ import annotations

import cv2
import numpy as np

from eye_type.layout import Chrome, Key, Rect
from eye_type.tracker import GazeSample

BG = (22, 22, 26)
SIDEBAR_BG = (16, 16, 20)
TEXT = (240, 240, 245)
MUTED = (160, 164, 176)
KEY = (52, 56, 68)
KEY_REGION = (46, 62, 92)
KEY_LETTER = (58, 78, 64)
KEY_ACTION = (62, 54, 48)
KEY_SUGGEST = (48, 62, 58)
HOVER = (86, 126, 186)
PROGRESS = (96, 206, 150)
GAZE = (80, 220, 255)
DANGER = (80, 90, 220)
OK = (110, 190, 120)
WARN = (70, 180, 230)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _fill_rect(canvas: np.ndarray, rect: Rect, color: tuple[int, int, int]) -> None:
    cv2.rectangle(
        canvas,
        (rect.x, rect.y),
        (rect.x + rect.w, rect.y + rect.h),
        color,
        thickness=-1,
    )


def _border(canvas: np.ndarray, rect: Rect, color: tuple[int, int, int], thickness: int = 2) -> None:
    cv2.rectangle(
        canvas,
        (rect.x, rect.y),
        (rect.x + rect.w - 1, rect.y + rect.h - 1),
        color,
        thickness,
    )


def fit_scale(text: str, max_w: int, max_h: int, thickness: int = 2) -> float:
    scale = max(0.45, min(2.6, max_h / 46))
    for _ in range(18):
        width, height = cv2.getTextSize(text, FONT, scale, thickness)[0]
        if width <= max_w and height <= max_h:
            return scale
        scale *= 0.88
    return scale


def draw_centered(canvas: np.ndarray, text: str, rect: Rect, color: tuple[int, int, int], scale: float | None = None) -> None:
    thickness = 2 if (scale or 1) >= 0.8 else 1
    scale = scale if scale is not None else fit_scale(text, int(rect.w * 0.86), int(rect.h * 0.55), thickness)
    width, height = cv2.getTextSize(text, FONT, scale, thickness)[0]
    x = int(rect.x + (rect.w - width) / 2)
    y = int(rect.y + (rect.h + height) / 2) - 2
    cv2.putText(canvas, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def tail_text(text: str, max_w: int, scale: float = 0.9) -> str:
    shown = text.replace("\n", " ")
    while shown and cv2.getTextSize(shown, FONT, scale, 2)[0][0] > max_w:
        shown = shown[1:]
    return shown


def blank(width: int, height: int) -> np.ndarray:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = BG
    return canvas


def draw_sidebar(
    canvas: np.ndarray,
    chrome: Chrome,
    frame: np.ndarray | None,
    sample: GazeSample | None,
    lines: list[tuple[str, tuple[int, int, int]]],
) -> None:
    _fill_rect(canvas, chrome.sidebar, SIDEBAR_BG)
    margin = 14
    title = "Camera"
    cv2.putText(canvas, title, (margin, 32), FONT, 0.7, TEXT, 2, cv2.LINE_AA)
    preview_top = 48
    preview_w = chrome.sidebar.w - margin * 2
    preview_h = int(preview_w * 0.75)
    preview = Rect(margin, preview_top, preview_w, preview_h)
    if frame is None:
        _fill_rect(canvas, preview, (30, 30, 34))
        draw_centered(canvas, "No camera", preview, MUTED, 0.6)
    else:
        annotated = frame.copy()
        _draw_debug(annotated, sample)
        fitted = cv2.resize(annotated, (preview.w, preview.h), interpolation=cv2.INTER_AREA)
        canvas[preview.y : preview.y + preview.h, preview.x : preview.x + preview.w] = fitted
    y = preview.y + preview.h + 28
    for text, color in lines:
        cv2.putText(canvas, text, (margin, y), FONT, 0.48, color, 1, cv2.LINE_AA)
        y += 22


def paint_head_box(frame: np.ndarray, face: tuple[float, float, float, float] | None, box: tuple[float, float, float, float], inside: bool) -> None:
    """Draw the allowed head area and the current face rectangle on the camera."""
    height, width = frame.shape[:2]

    def pixels(rect: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
        x, y, w, h = rect
        return int(x * width), int(y * height), max(1, int(w * width)), max(1, int(h * height))

    color = (80, 210, 120) if inside else (50, 50, 230)
    x, y, w, h = pixels(box)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
    cv2.putText(frame, "HEAD", (x + 8, y + 22), FONT, 0.6, color, 2, cv2.LINE_AA)
    if face is not None:
        fx, fy, fw, fh = pixels(face)
        cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (230, 230, 230), 1)


def _draw_debug(frame: np.ndarray, sample: GazeSample | None) -> None:
    if sample is None:
        return
    color = (80, 220, 120) if sample.valid else (60, 60, 220)
    for corners in (sample.left_corners, sample.right_corners):
        if corners:
            cv2.line(frame, corners[0], corners[1], color, 1, cv2.LINE_AA)
            cv2.circle(frame, corners[0], 3, color, -1, cv2.LINE_AA)
            cv2.circle(frame, corners[1], 3, color, -1, cv2.LINE_AA)
    for iris in (sample.left_iris, sample.right_iris):
        if iris:
            cv2.circle(frame, iris, 4, (0, 220, 255), -1, cv2.LINE_AA)


def draw_text_box(canvas: np.ndarray, rect: Rect, text: str) -> None:
    _fill_rect(canvas, rect, (32, 34, 40))
    _border(canvas, rect, (80, 84, 96), 1)
    shown = tail_text(text, rect.w - 24) if text else "Look at a group and hold still to type"
    color = TEXT if text else MUTED
    cv2.putText(canvas, shown, (rect.x + 12, rect.y + 38), FONT, 0.85, color, 2, cv2.LINE_AA)


def draw_keys(
    canvas: np.ndarray,
    keys: list[Key],
    active_id: str | None,
    progress: float,
) -> None:
    fills = {
        "region": KEY_REGION,
        "letter": KEY_LETTER,
        "action": KEY_ACTION,
        "suggestion": KEY_SUGGEST,
    }
    for key in keys:
        color = HOVER if key.id == active_id else fills.get(key.kind, KEY)
        _fill_rect(canvas, key.rect, color)
        _border(canvas, key.rect, (120, 140, 170) if key.id == active_id else (30, 32, 38), 2)
        draw_centered(canvas, key.label, key.rect, TEXT)
        if key.id == active_id and progress > 0:
            bar_h = max(8, int(key.rect.h * 0.08))
            bar_w = int(key.rect.w * progress)
            cv2.rectangle(
                canvas,
                (key.rect.x, key.rect.y + key.rect.h - bar_h),
                (key.rect.x + bar_w, key.rect.y + key.rect.h),
                PROGRESS,
                thickness=-1,
            )


def draw_status(canvas: np.ndarray, rect: Rect, text: str, color: tuple[int, int, int] = MUTED) -> None:
    cv2.putText(canvas, text, (rect.x, rect.y + 18), FONT, 0.48, color, 1, cv2.LINE_AA)


def draw_gaze(canvas: np.ndarray, x: float, y: float) -> None:
    center = (int(x), int(y))
    cv2.circle(canvas, center, 14, GAZE, 2, cv2.LINE_AA)
    cv2.circle(canvas, center, 3, GAZE, -1, cv2.LINE_AA)


def draw_dot(canvas: np.ndarray, x: int, y: int) -> None:
    cv2.circle(canvas, (x, y), 28, (40, 120, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, (x, y), 8, (250, 250, 255), -1, cv2.LINE_AA)


def draw_banner(canvas: np.ndarray, rect: Rect, title: str, detail: str) -> None:
    _fill_rect(canvas, rect, (32, 34, 40))
    cv2.putText(canvas, title, (rect.x + 12, rect.y + 26), FONT, 0.7, TEXT, 2, cv2.LINE_AA)
    cv2.putText(canvas, detail, (rect.x + 12, rect.y + 48), FONT, 0.5, MUTED, 1, cv2.LINE_AA)


def draw_report(canvas: np.ndarray, chrome: Chrome, lines: list[str], quality: str) -> None:
    color = {"good": OK, "usable": WARN, "poor": DANGER}.get(quality, TEXT)
    y = chrome.grid.y + 36
    for index, line in enumerate(lines):
        cv2.putText(
            canvas,
            line,
            (chrome.grid.x + 16, y),
            FONT,
            0.62,
            color if index == 0 else TEXT,
            1 if index else 2,
            cv2.LINE_AA,
        )
        y += 32
