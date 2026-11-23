import unittest

from eye_type.calibration import (
    Calibration,
    CalibrationError,
    GazeObservation,
    ScreenPoint,
    screen_errors,
)
from eye_type.head_box import NormRect, inside_guide, inside_lock, lock_from
from eye_type.dwell import DwellSelector
from eye_type.filters import GazeFilter
from eye_type.geometry import (
    LEFT_INNER,
    LEFT_IRIS,
    LEFT_LID_BOTTOM,
    LEFT_LID_TOP,
    LEFT_OUTER,
    RIGHT_INNER,
    RIGHT_IRIS,
    RIGHT_LID_BOTTOM,
    RIGHT_LID_TOP,
    RIGHT_OUTER,
    Landmark,
    both_eye_ratios,
    eye_aspect_ratio,
    is_blink,
)
from eye_type.geometry import LEFT_EAR, RIGHT_EAR
from eye_type.layout import build_keys, compute_chrome, hit_test, stable_target
from eye_type.text_engine import TextEngine, completions


def _mesh() -> list[Landmark]:
    return [Landmark(0.0, 0.0) for _ in range(478)]


def _set_eye(landmarks, outer, inner, top, bottom, iris, ix, iy):
    landmarks[outer] = Landmark(ix - 0.1, iy)
    landmarks[inner] = Landmark(ix + 0.1, iy)
    landmarks[top] = Landmark(ix, iy - 0.05)
    landmarks[bottom] = Landmark(ix, iy + 0.05)
    landmarks[iris] = Landmark(ix, iy)


class GazeRatioTests(unittest.TestCase):
    def test_both_eyes_agree_when_looking_to_image_right(self):
        landmarks = _mesh()
        # Image-left eye. Iris shifted toward the inner (image-right) corner.
        landmarks[LEFT_OUTER] = Landmark(0.20, 0.40)
        landmarks[LEFT_INNER] = Landmark(0.40, 0.40)
        landmarks[LEFT_LID_TOP] = Landmark(0.30, 0.35)
        landmarks[LEFT_LID_BOTTOM] = Landmark(0.30, 0.45)
        landmarks[LEFT_IRIS] = Landmark(0.35, 0.37)
        # Image-right eye. Iris shifted toward the outer (image-right) corner.
        landmarks[RIGHT_INNER] = Landmark(0.60, 0.40)
        landmarks[RIGHT_OUTER] = Landmark(0.80, 0.40)
        landmarks[RIGHT_LID_TOP] = Landmark(0.70, 0.35)
        landmarks[RIGHT_LID_BOTTOM] = Landmark(0.70, 0.45)
        landmarks[RIGHT_IRIS] = Landmark(0.75, 0.37)
        hx, hy = both_eye_ratios(landmarks)
        self.assertAlmostEqual(hx, 0.75, places=5)
        self.assertAlmostEqual(hy, 0.2, places=5)

    def test_center_iris_is_half(self):
        landmarks = _mesh()
        _set_eye(landmarks, LEFT_OUTER, LEFT_INNER, LEFT_LID_TOP, LEFT_LID_BOTTOM, LEFT_IRIS, 0.30, 0.40)
        _set_eye(landmarks, RIGHT_OUTER, RIGHT_INNER, RIGHT_LID_TOP, RIGHT_LID_BOTTOM, RIGHT_IRIS, 0.70, 0.40)
        # _set_eye places outer on the left of `ix`, which is correct for the left
        # eye but swaps the right eye. Rebuild the right eye explicitly.
        landmarks[RIGHT_INNER] = Landmark(0.60, 0.40)
        landmarks[RIGHT_OUTER] = Landmark(0.80, 0.40)
        landmarks[RIGHT_LID_TOP] = Landmark(0.70, 0.35)
        landmarks[RIGHT_LID_BOTTOM] = Landmark(0.70, 0.45)
        landmarks[RIGHT_IRIS] = Landmark(0.70, 0.40)
        landmarks[LEFT_IRIS] = Landmark(0.30, 0.40)
        hx, hy = both_eye_ratios(landmarks)
        self.assertAlmostEqual(hx, 0.5, places=5)
        self.assertAlmostEqual(hy, 0.5, places=5)

    def test_blink_is_low_eye_aspect_ratio(self):
        landmarks = _mesh()
        for indices, closed in ((LEFT_EAR, False), (RIGHT_EAR, False)):
            p1, p2, p3, p4, p5, p6 = indices
            landmarks[p1] = Landmark(0.0, 0.0)
            landmarks[p4] = Landmark(1.0, 0.0)
            landmarks[p2] = Landmark(0.3, -0.4)
            landmarks[p6] = Landmark(0.3, 0.4)
            landmarks[p3] = Landmark(0.7, -0.4)
            landmarks[p5] = Landmark(0.7, 0.4)
            self.assertGreater(eye_aspect_ratio(landmarks, indices), 0.4)
        self.assertFalse(is_blink(landmarks))
        for indices in (LEFT_EAR, RIGHT_EAR):
            p1, p2, p3, p4, p5, p6 = indices
            landmarks[p2] = Landmark(0.3, -0.02)
            landmarks[p6] = Landmark(0.3, 0.02)
            landmarks[p3] = Landmark(0.7, -0.02)
            landmarks[p5] = Landmark(0.7, 0.02)
        self.assertTrue(is_blink(landmarks))


class FilterTests(unittest.TestCase):
    def test_holds_through_a_blink_then_drops(self):
        filt = GazeFilter(window=3, hold_s=0.2)
        first = filt.update(True, 0.4, 0.6, 0.0, 0.1, 0.9, False, 1.0)
        self.assertAlmostEqual(first.hx, 0.4)
        held = filt.update(False, 0.0, 0.0, 0.0, 0.0, 0.0, True, 1.1)
        self.assertTrue(held.held)
        self.assertAlmostEqual(held.hx, 0.4)
        self.assertIsNone(filt.update(False, 0.0, 0.0, 0.0, 0.0, 0.0, True, 1.4))


class CalibrationTests(unittest.TestCase):
    def _fit_identity(self):
        cal = Calibration(min_samples=12)
        points = [
            ScreenPoint("Center", 0.5, 0.5),
            ScreenPoint("Left", 0.2, 0.5),
            ScreenPoint("Right", 0.8, 0.5),
            ScreenPoint("Top", 0.5, 0.2),
            ScreenPoint("Bottom", 0.5, 0.8),
        ]
        for point in points:
            cal.add(point, [GazeObservation(point.nx, point.ny, 0.02, 0.2) for _ in range(12)])
        cal.fit(points)
        return cal, points

    def test_identity_mapping(self):
        cal, points = self._fit_identity()
        for point in points:
            x, y = cal.map_ratio(point.nx, point.ny)
            self.assertAlmostEqual(x, point.nx, places=5)
            self.assertAlmostEqual(y, point.ny, places=5)

    def test_mirrored_horizontal_is_unflipped(self):
        cal = Calibration(min_samples=12)
        points = [
            ScreenPoint("Center", 0.5, 0.5),
            ScreenPoint("Left", 0.2, 0.5),
            ScreenPoint("Right", 0.8, 0.5),
            ScreenPoint("Top", 0.5, 0.2),
            ScreenPoint("Bottom", 0.5, 0.8),
        ]
        for point in points:
            cal.add(point, [GazeObservation(1.0 - point.nx, point.ny, 0.0, 0.2) for _ in range(12)])
        cal.fit(points)
        x, y = cal.map_ratio(1.0 - 0.2, 0.5)
        self.assertAlmostEqual(x, 0.2, places=5)
        self.assertAlmostEqual(y, 0.5, places=5)

    def test_flat_gaze_is_rejected(self):
        cal = Calibration(min_samples=12)
        points = [
            ScreenPoint("Center", 0.5, 0.5),
            ScreenPoint("Left", 0.2, 0.5),
            ScreenPoint("Right", 0.8, 0.5),
            ScreenPoint("Top", 0.5, 0.2),
            ScreenPoint("Bottom", 0.5, 0.8),
        ]
        for point in points:
            cal.add(point, [GazeObservation(0.45, 0.45, 0.0, 0.2) for _ in range(12)])
        with self.assertRaises(CalibrationError):
            cal.fit(points)

    def test_validation_error_and_head_drift(self):
        report = screen_errors([((0.5, 0.5), (0.5, 0.5)), ((0.6, 0.5), (0.5, 0.5))], 1000, 800)
        self.assertAlmostEqual(report.mean_px, 50.0, places=4)
        self.assertAlmostEqual(report.worst_px, 100.0, places=4)
        cal, _points = self._fit_identity()
        warn, pause = cal.head_drift(0.02, 0.2)
        self.assertFalse(warn)
        self.assertFalse(pause)
        warn, pause = cal.head_drift(0.2, 0.2)
        self.assertTrue(pause)

    def test_ridge_training_follows_the_saved_looks(self):
        cal = Calibration(min_samples=8)
        points = [
            ScreenPoint("Center", 0.5, 0.5),
            ScreenPoint("Left", 0.2, 0.5),
            ScreenPoint("Right", 0.8, 0.5),
            ScreenPoint("Top", 0.5, 0.2),
            ScreenPoint("Bottom", 0.5, 0.8),
        ]
        for point in points:
            cal.add(point, [GazeObservation(point.nx, point.ny, 0.02, 0.2) for _ in range(8)])
        cal.train(points)
        x, y = cal.predict(0.2, 0.5, 0.02, 0.2)
        self.assertAlmostEqual(x, 0.2, delta=0.08)
        self.assertAlmostEqual(y, 0.5, delta=0.08)
        self.assertEqual(cal.trained_points, 5)

    def test_axes_stay_separate_and_snap_to_the_nearest_key(self):
        cal, _points = self._fit_identity()
        x, y = cal.map_ratio(0.2, 0.2)
        self.assertAlmostEqual(x, 0.2, places=5)
        self.assertAlmostEqual(y, 0.2, places=5)
        self.assertEqual(cal.nearest_zone(0.2, 0.5), "Left")
        self.assertEqual(cal.nearest_zone(0.5, 0.2), "Top")
        self.assertFalse(cal.outside_grid(0.5))
        self.assertTrue(cal.outside_grid(1.2))


class HeadBoxTests(unittest.TestCase):
    def test_face_must_stay_near_the_locked_pose(self):
        face = NormRect(0.30, 0.12, 0.40, 0.62)
        self.assertTrue(inside_guide(face))
        locked = lock_from(face, 0.01, 0.2)
        self.assertTrue(inside_lock(face, 0.01, 0.2, locked))
        self.assertFalse(inside_lock(face, 0.2, 0.2, locked))
        shifted = NormRect(0.0, 0.12, 0.22, 0.40)
        self.assertFalse(inside_lock(shifted, 0.01, 0.2, locked))


class HeadShakeTests(unittest.TestCase):
    def test_a_left_right_shake_goes_back_once(self):
        from eye_type.gesture import HeadShake

        shake = HeadShake(window_s=0.6, cooldown_s=1.0)
        for step, yaw in enumerate((0.0, 0.02, 0.08, 0.12, 0.02, -0.08, -0.12, -0.02)):
            fired = shake.update(yaw, step * 0.07)
        self.assertTrue(fired)
        self.assertFalse(shake.update(0.12, 0.7))

    def test_a_slow_turn_is_not_a_shake(self):
        from eye_type.gesture import HeadShake

        shake = HeadShake()
        fired = False
        for step in range(10):
            fired = shake.update(0.01 * step, step * 0.05) or fired
        self.assertFalse(fired)


class DwellTests(unittest.TestCase):
    def test_fires_after_dwell_and_then_cools_down(self):
        dwell = DwellSelector(dwell_s=0.9, cooldown_s=0.5)
        self.assertIsNone(dwell.update("region:ABC", 0.0))
        self.assertIsNone(dwell.update("region:ABC", 0.89))
        self.assertEqual(dwell.update("region:ABC", 0.9), "region:ABC")
        self.assertIsNone(dwell.update("region:ABC", 1.1))
        self.assertIsNone(dwell.update("region:DEF", 1.5))
        self.assertEqual(dwell.update("region:DEF", 2.4), "region:DEF")

    def test_leaving_the_target_resets(self):
        dwell = DwellSelector(dwell_s=1.0, cooldown_s=0.0)
        dwell.update("a", 0.0)
        dwell.update("a", 0.8)
        dwell.update("b", 0.9)
        dwell.update("b", 1.2)
        self.assertIsNone(dwell.update("b", 2.1))
        self.assertEqual(dwell.update("b", 2.2), "b")

    def test_a_brief_slip_does_not_cancel_dwell(self):
        dwell = DwellSelector(dwell_s=1.0, cooldown_s=0.0, grace_s=0.18)
        dwell.update("a", 0.0)
        self.assertIsNone(dwell.update("b", 0.7))
        self.assertEqual(dwell.target, "a")
        self.assertEqual(dwell.update("a", 1.0), "a")


class TextTests(unittest.TestCase):
    def setUp(self):
        self.engine = TextEngine(["hello", "help", "held", "water", "home"])

    def test_prefix_completions_keep_frequency_order(self):
        self.assertEqual(completions(self.engine.words, "hel"), ["hello", "help", "held"])
        self.assertEqual(completions(self.engine.words, "hello"), [])

    def test_word_replaces_prefix_and_undo_restores_it(self):
        for ch in "hel":
            self.engine.insert_char(ch)
        self.assertEqual(self.engine.text, "Hel")
        self.engine.insert_word("hello")
        self.assertEqual(self.engine.text, "Hello ")
        self.engine.undo()
        self.assertEqual(self.engine.text, "Hel")

    def test_phrase_backspace_and_suggestions(self):
        labels, kind = self.engine.suggestions()
        self.assertEqual(kind, "phrase")
        self.assertIn("Water", labels)
        self.engine.insert_phrase("Water")
        self.engine.backspace()
        self.assertEqual(self.engine.text, "Water")
        self.engine.insert_space()
        self.assertTrue(self.engine.text.endswith(" "))


class LayoutTests(unittest.TestCase):
    def test_regions_and_sticky_hit(self):
        chrome = compute_chrome(1280, 900)
        self.assertGreater(chrome.grid.h, 200)
        keys = build_keys(chrome, "regions", "", ["Yes", "No"])
        regions = [key for key in keys if key.kind == "region"]
        self.assertEqual(len(regions), 9)
        cx, cy = regions[0].rect.center()
        self.assertEqual(hit_test(keys, cx, cy), regions[0].id)
        self.assertEqual(hit_test(keys, cx - 10, cy, sticky_id=regions[0].id, pad=16), regions[0].id)
        letters = build_keys(chrome, "letters", "ABC", [])
        self.assertEqual([key.label for key in letters if key.kind == "letter"], ["A", "B", "C"])

    def test_highlight_stays_until_gaze_is_clearly_in_the_next_key(self):
        chrome = compute_chrome(1280, 900)
        keys = [key for key in build_keys(chrome, "regions", "", []) if key.kind == "region"]
        first, second = keys[0], keys[1]
        edge_x = first.rect.x + first.rect.w + 15
        edge_y = first.rect.center()[1]
        self.assertEqual(stable_target(keys, edge_x, edge_y, first.id), first.id)
        moved_x, moved_y = second.rect.center()
        self.assertEqual(stable_target(keys, moved_x, moved_y, first.id), second.id)


if __name__ == "__main__":
    unittest.main()
