"""Camera loop: calibrate, validate, then dwell-type on the 3×3 keyboard."""

from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from eye_type.calibration import (
    Calibration,
    CalibrationError,
    GazeObservation,
    calibration_rounds,
    same_keyboard_cell,
    screen_errors,
)
from eye_type.dwell import DwellSelector
from eye_type.filters import GazeFilter
from eye_type.geometry import EXTREME_YAW_PROXY
from eye_type.gesture import HeadShake
from eye_type.head_box import GUIDE, NormRect, inside_guide, inside_lock, lock_from
from eye_type.layout import Key, build_keys, compute_chrome, hit_test, split, stable_target
from eye_type.render import (
    DANGER,
    MUTED,
    OK,
    TEXT,
    WARN,
    blank,
    draw_banner,
    draw_dot,
    draw_gaze,
    draw_keys,
    draw_report,
    draw_sidebar,
    draw_status,
    draw_text_box,
    paint_head_box,
)
from eye_type.text_engine import TextEngine, load_word_list
from eye_type.tracker import GazeSample, GazeTracker

WINDOW = "Eye Gaze Typing"
WORDS = Path(__file__).resolve().parent.parent / "data" / "common_words.txt"
SAVED_MODEL = Path(__file__).resolve().parent.parent / "models" / "gaze_model.json"
SAMPLE_COUNT = 20


def _speak_async(text: str, flag: dict) -> None:
    def run() -> None:
        try:
            if sys.platform == "darwin":
                subprocess.run(["say", text], check=False)
                return
            import pyttsx3

            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
        except Exception as exc:
            print(f"Speech failed: {exc}")
        finally:
            flag["speaking"] = False

    threading.Thread(target=run, daemon=True).start()


class EyeTypeApp:
    def __init__(self, camera: int, width: int, height: int, dwell_s: float):
        self.camera_index = camera
        self.width = width
        self.height = height
        self.mode = "lock"
        self.calibration = Calibration()
        self.filter = GazeFilter()
        self.dwell = DwellSelector(dwell_s=dwell_s, cooldown_s=0.7, grace_s=0.2)
        self.text = TextEngine(load_word_list(WORDS))
        self.screen = "regions"
        self.group = ""
        self.point_index = 0
        self.bucket: list[GazeObservation] = []
        self.settle_until = 0.0
        self.validation_errors: list[tuple[tuple[float, float], tuple[float, float]]] = []
        self.report = None
        self.note = ""
        self.note_until = 0.0
        self.started = time.monotonic()
        self.typing_started: float | None = None
        self.selections = 0
        self.speech = {"speaking": False}
        self.click: tuple[int, int] | None = None
        self.pointer: tuple[float, float] | None = None
        self.zone_prefer: str | None = None
        self.validation_gaze: list[tuple[tuple[float, float], tuple[float, float]]] = []
        self.rounds, self.checks = calibration_rounds(width, height)
        self.round = 0
        self.targets = self.rounds[0]
        self.all_points = []
        self.head_lock = None
        self.lock_run = 0
        self.head_ok = False
        self.head_message = "Move your face into the box"
        self._screen_xy: tuple[float, float] | None = None
        self.reuse = False
        self.mode = "choose" if Calibration.load(SAVED_MODEL) is not None else "lock"
        self.shake = HeadShake()
        self.extra_index = 0
        self.check_sets: list[tuple[list[GazeObservation], object]] = []

    def run(self) -> int:
        tracker = GazeTracker()
        cap = cv2.VideoCapture(self.camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            tracker.close()
            print(
                "Could not open the camera. On macOS, allow Camera access for "
                "the app running this script (Terminal or Cursor), then try again."
            )
            return 1
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, self.width, self.height)
        cv2.setMouseCallback(WINDOW, self._on_mouse)
        self.settle_until = time.monotonic() + 0.8
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Camera frame was empty.")
                    return 1
                frame = cv2.flip(frame, 1)
                sample = tracker.process(frame)
                now = time.monotonic()
                self._step(sample, now)
                canvas = self._draw(frame, sample, now)
                cv2.imshow(WINDOW, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    self._print_summary(now)
                    return 0
                self._hotkey(key)
        finally:
            cap.release()
            tracker.close()
            cv2.destroyAllWindows()

    def _on_mouse(self, event, x, y, flags, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.click = (x, y)

    def _hotkey(self, key: int) -> None:
        if key in (ord("+"), ord("=")):
            self.dwell.set_dwell(self.dwell.dwell_s + 0.1)
            self._set_note(f"Dwell {self.dwell.dwell_s:.1f}s")
        elif key == ord("-"):
            self.dwell.set_dwell(self.dwell.dwell_s - 0.1)
            self._set_note(f"Dwell {self.dwell.dwell_s:.1f}s")
        elif key == ord("c"):
            self._begin_calibration()
        elif key == 13:  # Enter
            if self.mode == "review":
                self.mode = "type"
                if self.typing_started is None:
                    self.typing_started = time.monotonic()
                self.filter.reset()
                self._set_note("Typing")
        elif key == ord("r") and self.mode == "review":
            self._begin_calibration()
        elif self.mode == "choose" and key == ord("t"):
            self._begin_calibration()
        elif self.mode == "choose" and key == ord("u"):
            loaded = Calibration.load(SAVED_MODEL)
            if loaded is not None:
                self.calibration = loaded
                self.reuse = True
                self.mode = "lock"
                self.lock_run = 0

    def _set_note(self, text: str, seconds: float = 1.4) -> None:
        self.note = text
        self.note_until = time.monotonic() + seconds

    def _begin_calibration(self) -> None:
        self.mode = "lock"
        self.calibration.clear()
        self.point_index = 0
        self.bucket = []
        self.validation_errors = []
        self.validation_gaze = []
        self.report = None
        self.filter.reset()
        self.zone_prefer = None
        self.pointer = None
        self.settle_until = time.monotonic() + 0.8
        self.screen = "regions"
        self.group = ""
        self.round = 0
        self.targets = self.rounds[0]
        self.all_points = []
        self.head_lock = None
        self.lock_run = 0
        self.reuse = False
        self.extra_index = 0
        self.check_sets = []
        self.shake = HeadShake()
        self._screen_xy = None

    def _update_head(self, sample: GazeSample) -> None:
        if not sample.face_found or sample.face_rect is None:
            self.head_ok = False
            self.head_message = "No face — move into the box"
            return
        face = NormRect(*sample.face_rect)
        if self.head_lock is None:
            self.head_ok = inside_guide(face)
            self.head_message = "Hold still inside the box" if self.head_ok else "Move your face into the box"
            return
        self.head_ok = inside_lock(face, sample.yaw_proxy, sample.pitch_proxy, self.head_lock)
        self.head_message = "Head in box" if self.head_ok else "Put your head back in the box"

    def _box_tuple(self) -> tuple[float, float, float, float]:
        rect = self.head_lock.box if self.head_lock is not None else GUIDE
        return rect.x, rect.y, rect.w, rect.h

    def _step_lock(self, sample: GazeSample) -> None:
        if self.head_ok and sample.face_rect is not None:
            self.lock_run += 1
        else:
            self.lock_run = 0
        if self.lock_run < 18 or sample.face_rect is None:
            return
        self.head_lock = lock_from(NormRect(*sample.face_rect), sample.yaw_proxy, sample.pitch_proxy)
        if self.reuse:
            center = next(point for point in self.rounds[0] if point.name == "Center")
            self.targets = [center]
            self.point_index = 0
            self.bucket = []
            self.mode = "recenter"
            self.filter.reset()
            self.settle_until = time.monotonic() + 0.5
            self._set_note("Look at the center dot once to line up the saved model.", 2.5)
            return
        self.mode = "calibrate"
        self.round = 0
        self.targets = self.rounds[0]
        self.point_index = 0
        self.bucket = []
        self.filter.reset()
        self.settle_until = time.monotonic() + 0.6
        self._set_note("Head locked. Look at each dot with your eyes only.", 2.5)

    def _smoothed(self, sample: GazeSample, now: float):
        return self.filter.update(
            valid=sample.valid,
            hx=sample.hx,
            hy=sample.hy,
            yaw_proxy=sample.yaw_proxy,
            pitch_proxy=sample.pitch_proxy,
            confidence=sample.confidence,
            blink=sample.blink,
            now=now,
        )

    def _step(self, sample: GazeSample, now: float) -> None:
        click = self.click
        self.click = None
        self._update_head(sample)
        if self.mode == "type" and sample.face_found and self.shake.update(sample.yaw_proxy, now):
            self._go_back()
            self._set_note("Head shake: back")
        if self.mode in ("choose", "review", "type"):
            self._step_keys(sample, now, click)
        elif self.mode == "lock":
            self._step_lock(sample)
        elif self.mode == "recenter":
            self._step_collect(sample, now, self.targets, self._finish_recenter)
        elif self.mode == "calibrate":
            self._step_collect(sample, now, self.targets, self._finish_calibration_point)
        elif self.mode == "validate":
            self._step_collect(sample, now, self.checks, self._finish_validation_point)

    def _step_collect(self, sample: GazeSample, now: float, points, on_done) -> None:
        if self.point_index >= len(points):
            return
        usable = self.head_ok and sample.face_found and sample.valid and not sample.blink
        if usable and abs(sample.yaw_proxy) <= EXTREME_YAW_PROXY:
            gaze = self._smoothed(sample, now)
        else:
            gaze = None
        if now < self.settle_until or gaze is None or gaze.held:
            return
        self.bucket.append(
            GazeObservation(gaze.hx, gaze.hy, gaze.yaw_proxy, gaze.pitch_proxy)
        )
        if len(self.bucket) >= SAMPLE_COUNT:
            on_done(points)

    def _finish_calibration_point(self, points) -> None:
        point = points[self.point_index]
        try:
            self.calibration.add(point, self.bucket)
        except CalibrationError as exc:
            self._set_note(str(exc), 2.5)
            self.bucket = []
            return
        self.all_points.append(point)
        self.bucket = []
        self.point_index += 1
        self.filter.reset()
        self.settle_until = time.monotonic() + 0.7
        if self.point_index >= len(points):
            try:
                self.calibration.train(self.all_points)
            except CalibrationError as exc:
                self._set_note(str(exc), 3.0)
                self._begin_calibration()
                return
            self.validation_errors = []
            self.validation_gaze = []
            self.check_sets = []
            self.mode = "validate"
            self.point_index = 0
            self._set_note(
                f"Trained on {self.calibration.trained_points} dots. Checking that model.",
                2.4,
            )

    def _finish_validation_point(self, points) -> None:
        point = points[self.point_index]
        hx = sorted(item.hx for item in self.bucket)[len(self.bucket) // 2]
        hy = sorted(item.hy for item in self.bucket)[len(self.bucket) // 2]
        yaw = sorted(item.yaw_proxy for item in self.bucket)[len(self.bucket) // 2]
        pitch = sorted(item.pitch_proxy for item in self.bucket)[len(self.bucket) // 2]
        predicted = self.calibration.predict(hx, hy, yaw, pitch)
        self.validation_errors.append((predicted, (point.nx, point.ny)))
        self.validation_gaze.append((predicted, (point.nx, point.ny)))
        self.check_sets.append((list(self.bucket), point))
        self.bucket = []
        self.point_index += 1
        self.filter.reset()
        self.settle_until = time.monotonic() + 0.6
        if self.point_index >= len(points):
            hits = sum(
                same_keyboard_cell(predicted, target, self.width, self.height)
                for predicted, target in self.validation_gaze
            )
            frame_hits = 0
            frame_total = 0
            for frames, check_point in self.check_sets:
                for item in frames:
                    frame_total += 1
                    guess = self.calibration.predict(item.hx, item.hy, item.yaw_proxy, item.pitch_proxy)
                    frame_hits += int(
                        same_keyboard_cell(guess, (check_point.nx, check_point.ny), self.width, self.height)
                    )
            frame_accuracy = frame_hits / frame_total if frame_total else 0.0
            self.report = screen_errors(
                self.validation_errors,
                self.width,
                self.height,
                zone_hits=hits,
                zone_total=len(self.validation_gaze),
                frame_accuracy=frame_accuracy,
            )
            if self.report.quality == "poor" and self.round < len(self.rounds) - 1:
                self.round += 1
                self.targets = self.rounds[self.round]
                self.point_index = 0
                self.bucket = []
                self.mode = "calibrate"
                self.filter.reset()
                self.settle_until = time.monotonic() + 0.7
                self._set_note("Not yet. More dots, then it trains again.", 2.8)
                return
            self.mode = "review"
            if self.report.quality != "poor":
                self.calibration.save(SAVED_MODEL, self.report.quality)
                self._set_note("Saved. You can open the keyboard.")
            else:
                self._set_note("Look at Continue, or press Enter")

    def _finish_recenter(self, points) -> None:
        del points
        hx = sorted(item.hx for item in self.bucket)[len(self.bucket) // 2]
        hy = sorted(item.hy for item in self.bucket)[len(self.bucket) // 2]
        center = self.calibration.center_feature()
        if center is not None:
            self.calibration.bias_hx = hx - center[0]
            self.calibration.bias_hy = hy - center[1]
        self.bucket = []
        self.mode = "type"
        if self.typing_started is None:
            self.typing_started = time.monotonic()
        self._set_note("Using the saved model")

    def _live_gaze(self, sample: GazeSample, now: float):
        gaze = self._smoothed(sample, now)
        if gaze is None or not self.calibration.ready or gaze.confidence < 0.5:
            return None
        _warn, pause = self.calibration.head_drift(gaze.yaw_proxy, gaze.pitch_proxy)
        if pause or (self.head_lock is not None and not self.head_ok):
            return None
        return gaze

    def _predict_pixels(self, gaze) -> tuple[float, float]:
        nx, ny = self.calibration.predict(gaze.hx, gaze.hy, gaze.yaw_proxy, gaze.pitch_proxy)
        x = nx * self.width
        y = ny * self.height
        if self._screen_xy is None:
            self._screen_xy = (x, y)
        else:
            px, py = self._screen_xy
            x = px * 0.72 + x * 0.28
            y = py * 0.72 + y * 0.28
            self._screen_xy = (x, y)
        return x, y

    def _selection(self, keys, gaze) -> str | None:
        """Hold the current key until the smoothed gaze is clearly inside another."""
        x, y = self._predict_pixels(gaze)
        target = stable_target(keys, x, y, self.dwell.target)
        if target:
            for key in keys:
                if key.id == target and key.kind in ("region", "letter", "action", "suggestion"):
                    self.pointer = key.rect.center()
                    return target
        self.pointer = (x, y)
        return target

    def _step_keys(self, sample: GazeSample, now: float, click) -> None:
        chrome = compute_chrome(self.width, self.height)
        labels, kind = self.text.suggestions()
        if self.mode == "choose":
            keys = self._choice_keys(chrome)
        elif self.mode == "review":
            keys = self._review_keys(chrome)
        else:
            keys = build_keys(chrome, self.screen, self.group, labels)

        fired = None
        if click is not None:
            fired = hit_test(keys, click[0], click[1])
            if fired:
                self.dwell.cooldown_until = now + self.dwell.cooldown_s
                self.dwell.target = None
                self.dwell.progress = 0.0
        if fired is None:
            gaze = self._live_gaze(sample, now)
            if gaze is None:
                self.pointer = None
                self._screen_xy = None
                target_id = None
            elif self.mode == "review":
                self.pointer = self._predict_pixels(gaze)
                target_id = stable_target(keys, self.pointer[0], self.pointer[1], self.dwell.target)
            else:
                target_id = self._selection(keys, gaze)
            fired = self.dwell.update(target_id, now)
        if not fired:
            return
        if fired == "continue":
            self.mode = "type"
            if self.typing_started is None:
                self.typing_started = now
            self.filter.reset()
            self._set_note("Typing")
        elif fired == "retry" or fired == "train-again":
            self._begin_calibration()
        elif fired == "use-saved":
            loaded = Calibration.load(SAVED_MODEL)
            if loaded is not None:
                self.calibration = loaded
                self.reuse = True
                self.mode = "lock"
                self.lock_run = 0
                self._set_note("Lock your head, then look at center once.", 2.5)
        else:
            self._activate(fired, labels, kind)

    def _activate(self, key_id: str, labels: list[str], kind: str) -> None:
        self.selections += 1
        if key_id.startswith("region:"):
            self.group = key_id.split(":", 1)[1]
            self.screen = "letters"
            self.zone_prefer = None
            self._set_note(self.group)
            return
        if key_id.startswith("letter:"):
            self.text.insert_char(key_id.split(":", 1)[1])
            self.screen = "regions"
            self.group = ""
            self.zone_prefer = None
            self._set_note(self.text.text[-1:])
            return
        if key_id.startswith("suggest:"):
            index = int(key_id.split(":", 1)[1])
            if index >= len(labels):
                return
            if kind == "phrase":
                self.text.insert_phrase(labels[index])
            else:
                self.text.insert_word(labels[index])
            self.screen = "regions"
            self.group = ""
            self._set_note(labels[index])
            return
        actions = {
            "back": self._go_back,
            "space": self.text.insert_space,
            "backspace": self.text.backspace,
            "undo": self.text.undo,
            "speak": self._speak,
            "calibrate": self._begin_calibration,
        }
        action = actions.get(key_id)
        if action:
            action()

    def _go_back(self) -> None:
        if self.screen == "letters":
            self.screen = "regions"
            self.group = ""
            self.zone_prefer = None
            self._set_note("Back")
        else:
            self._set_note("Already at the top")

    def _speak(self) -> None:
        spoken = self.text.text.strip()
        if not spoken:
            self._set_note("Nothing to speak")
            return
        if self.speech["speaking"]:
            self._set_note("Already speaking")
            return
        self.speech["speaking"] = True
        self._set_note("Speaking")
        _speak_async(spoken, self.speech)

    def _choice_keys(self, chrome):
        rects = split(chrome.controls, 2, 1)
        return [
            Key("train-again", "Train again", rects[0], "action"),
            Key("use-saved", "Use saved", rects[1], "action"),
        ]

    def _review_keys(self, chrome):
        rects = split(chrome.controls, 2, 1)
        return [
            Key("retry", "Train again", rects[0], "action"),
            Key("continue", "Open keyboard", rects[1], "action"),
        ]

    def _draw(self, frame: np.ndarray, sample: GazeSample, now: float) -> np.ndarray:
        canvas = blank(self.width, self.height)
        chrome = compute_chrome(self.width, self.height)
        preview = frame.copy()
        paint_head_box(preview, sample.face_rect, self._box_tuple(), self.head_ok)
        draw_sidebar(canvas, chrome, preview, sample, self._sidebar_lines(sample))
        if self.mode == "choose":
            draw_banner(canvas, chrome.text, "A saved calibration is ready", "Click a button, or press T to train and U to reuse")
            draw_keys(canvas, self._choice_keys(chrome), self.dwell.target, self.dwell.progress)
        elif self.mode == "lock":
            draw_banner(
                canvas,
                chrome.text,
                f"Fit your head in the box  {self.lock_run}/18",
                self.head_message,
            )
        elif self.mode in ("calibrate", "validate", "recenter"):
            self._draw_collect(canvas, chrome, sample, now)
        elif self.mode == "review":
            self._draw_review(canvas, chrome, sample, now)
        else:
            self._draw_typing(canvas, chrome, sample, now)
        return canvas

    def _sidebar_lines(self, sample: GazeSample) -> list[tuple[str, tuple[int, int, int]]]:
        lines: list[tuple[str, tuple[int, int, int]]] = []
        if not sample.face_found:
            lines.append(("No face in frame", DANGER))
        elif sample.blink:
            lines.append(("Blink", WARN))
        elif sample.valid:
            lines.append(("Eyes tracked", OK))
            lines.append((f"iris  {sample.hx:.2f}, {sample.hy:.2f}", TEXT))
        else:
            lines.append(("Eyes not clear", WARN))
        lines.append((f"head  {sample.yaw_proxy:+.2f}, {sample.pitch_proxy:+.2f}", MUTED))
        lines.append((self.head_message, OK if self.head_ok else DANGER))
        lines.append(("Q quit   C recalibrate", MUTED))
        lines.append(("+ / - dwell time", MUTED))
        if self.calibration.ready and self.report is not None:
            lines.append((f"Check: {self.report.quality}", OK if self.report.quality == "good" else WARN))
        return lines

    def _draw_collect(self, canvas: np.ndarray, chrome, sample: GazeSample, now: float) -> None:
        points = self.targets if self.mode in ("calibrate", "recenter") else self.checks
        if self.point_index >= len(points):
            return
        point = points[self.point_index]
        x = int(point.nx * self.width)
        y = int(point.ny * self.height)
        draw_dot(canvas, x, y)
        if self.mode == "recenter":
            phase = "Line up saved model"
        elif self.mode == "calibrate":
            phase = "Collect"
        else:
            phase = "Check"
        title = f"Round {self.round + 1}/3  {phase}  {self.point_index + 1}/{len(points)}  {point.name}"
        if not self.head_ok:
            detail = self.head_message
        elif now < self.settle_until:
            detail = "Look at the orange dot. Keep your head in the box"
        elif not sample.face_found:
            detail = "No face — move into the box"
        elif sample.blink:
            detail = "Eyes closed — look at the dot"
        elif not sample.valid:
            detail = "Eyes not clear — face the camera"
        elif abs(sample.yaw_proxy) > EXTREME_YAW_PROXY:
            detail = "Face the screen and put your head back in the box"
        else:
            detail = f"Keep looking  {len(self.bucket)}/{SAMPLE_COUNT}"
        draw_banner(canvas, chrome.text, title, detail)
        if self.note and now < self.note_until:
            draw_status(canvas, chrome.status, self.note, WARN)

    def _draw_review(self, canvas, chrome, sample, now: float) -> None:
        assert self.report is not None
        trained = (
            f"Trained on {self.calibration.trained_frames} frames from "
            f"{self.calibration.trained_points} dots."
        )
        advice = {
            "good": "The check dots landed on the right keys.",
            "usable": "Good enough for the big keys. You can open the keyboard.",
            "poor": "Still missing keys. You can continue, or train again.",
        }[self.report.quality]
        draw_report(
            canvas,
            chrome,
            [
                self.report.summary(),
                trained,
                "Eyes come from MediaPipe. Your looks train the screen mapping.",
                advice,
            ],
            self.report.quality,
        )
        keys = self._review_keys(chrome)
        progress = self.dwell.progress
        active = self.dwell.target
        draw_keys(canvas, keys, active, progress)
        self._draw_live_gaze(canvas, sample, now)

    def _draw_typing(self, canvas, chrome, sample, now: float) -> None:
        draw_text_box(canvas, chrome.text, self.text.text)
        labels, _kind = self.text.suggestions()
        keys = build_keys(chrome, self.screen, self.group, labels)
        draw_keys(canvas, keys, self.dwell.target, self.dwell.progress)
        self._draw_live_gaze(canvas, sample, now)
        draw_status(canvas, chrome.status, self._status_line(sample, now), MUTED)

    def _draw_live_gaze(self, canvas, sample, now: float) -> None:
        if self.pointer is None:
            return
        x, y = self.pointer
        if -40 <= x <= self.width + 40 and -40 <= y <= self.height + 40:
            draw_gaze(canvas, x, y)

    def _status_line(self, sample: GazeSample, now: float) -> str:
        if self.note and now < self.note_until:
            prefix = self.note + "   "
        else:
            prefix = ""
        if not sample.face_found:
            state = "No face — move into the box"
        elif self.head_lock is not None and not self.head_ok:
            state = self.head_message
        elif sample.blink:
            state = "Blink"
        else:
            warn, pause = (False, False)
            if self.filter.last is not None and self.calibration.ready:
                warn, pause = self.calibration.head_drift(
                    self.filter.last.yaw_proxy, self.filter.last.pitch_proxy
                )
            if pause:
                state = "Head moved — hold still, selection paused"
            elif warn:
                state = "Head shifting — try to stay still"
            elif self.screen == "letters":
                state = f"Pick a letter in {self.group}. Shake your head to go back"
            else:
                state = "Look at a group and hold"
        if self.typing_started is None:
            return f"{prefix}{state}    dwell {self.dwell.dwell_s:.1f}s"
        minutes = max((now - self.typing_started) / 60.0, 1 / 60)
        chars = len(self.text.text.strip())
        wpm = (chars / 5.0) / minutes
        return f"{prefix}{state}    dwell {self.dwell.dwell_s:.1f}s    ~{wpm:.1f} wpm output"

    def _print_summary(self, now: float) -> None:
        start = self.typing_started or self.started
        minutes = max((now - start) / 60.0, 1e-6)
        chars = len(self.text.text.strip())
        wpm = (chars / 5.0) / minutes
        print(
            f"Session: {self.selections} selections, {chars} characters, "
            f"{minutes:.1f} min, ~{wpm:.1f} WPM output rate."
        )
        print(f"Text: {self.text.text.strip() or '(empty)'}")
        if self.report is not None:
            print(f"Calibration: {self.report.summary()}")


def self_check() -> int:
    """Load the landmarker and run one blank frame through it."""
    from eye_type.tracker import GazeTracker

    tracker = GazeTracker()
    blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    sample = tracker.process(blank_frame)
    tracker.close()
    if sample.face_found:
        print("Self-check unexpected: a face was found in a blank frame.")
        return 1
    print("Self-check ok: Face Landmarker loaded and a blank frame returned no face.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Webcam eye-gaze keyboard")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--dwell", type=float, default=1.0, help="Seconds to look before a selection")
    parser.add_argument("--self-check", action="store_true", help="Load the model and exit")
    args = parser.parse_args(argv)
    if args.self_check:
        return self_check()
    app = EyeTypeApp(args.camera, args.width, args.height, args.dwell)
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
