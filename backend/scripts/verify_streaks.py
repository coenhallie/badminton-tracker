"""Offline tests for optional TrackNet motion-blur refinement. No video or weights needed."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shuttle_tracking import ShuttleTracker
from shuttle_tracking.streaks import measure_streaks


def heatmap_index(xy):
    return (np.asarray(xy)+.5)*512/960-.5


class StreakTests(unittest.TestCase):
    def setUp(self):
        gray = np.full((540, 960), 60, np.uint8)
        self.images = [gray.copy() for _ in range(5)]
        # A faint streak whose leading edge is closer to the heatmap maximum.
        cv2.rectangle(self.images[2], (390, 198), (410, 202), 110, cv2.FILLED)
        self.peaks = np.zeros((3, 4, 5), np.float32)
        self.peaks[1, 1, :3] = [*heatmap_index([409, 200]), .62]
        self.peaks[2, 0, :3] = [*heatmap_index([443, 200]), .66]

    def measure(self):
        kernel = np.ones((3, 3), np.uint8)
        frames = [(image, cv2.dilate(image, kernel)) for image in self.images]
        out = np.zeros((4, 3), np.float32)
        saved = self.peaks.copy()
        measure_streaks(frames, self.peaks, out)
        np.testing.assert_array_equal(saved, self.peaks)
        return out

    def test_recentres_only_supported_slot_in_heatmap_coordinates(self):
        out = self.measure()
        np.testing.assert_allclose(out[1, :2], heatmap_index([400, 200]), atol=.01)
        self.assertEqual(out[1, 2], 50)
        self.assertFalse(out[[0, 2, 3]].any())

    def test_tracker_writes_centre_frame_and_resets_at_time_gaps(self):
        for gap in (0., .2):
            tracker = ShuttleTracker(5, 960, 540, 30.)
            tracker.peaks[1:4] = self.peaks
            for i, gray in enumerate(self.images):
                image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                tracker.observe(i, i/30+(gap if i >= 3 else 0), image, [])
            self.assertIsNone(tracker.error)
            expected = np.zeros_like(tracker.streaks)
            if not gap:
                expected[2] = self.measure()
            np.testing.assert_allclose(tracker.streaks, expected)

    def test_diagonal_motion_with_only_preceding_support(self):
        self.images[2].fill(60)
        cv2.line(self.images[2], (393, 207), (407, 193), 104, thickness=3)
        self.peaks[1, 1, :2] = heatmap_index([405, 195])
        self.peaks[2] = 0
        self.peaks[0, 3, :3] = [*heatmap_index([383, 217]), .69]
        np.testing.assert_allclose(self.measure()[1, :2], heatmap_index([400, 200]), atol=.01)

    def test_ignore_static_or_persistent_light(self):
        self.images[0][:] = self.images[2]
        self.assertFalse(self.measure().any())

    def test_ignore_missing_and_weak_model_peaks(self):
        for score in (0., .23):
            self.peaks[1, 1, 2] = score
            self.assertFalse(self.measure().any())

    def test_ignore_slow_unrelated_and_missing_neighbours(self):
        for neighbour in ([409, 200], [414, 200], [409, 232], [534, 200]):
            self.peaks[2, 0, :2] = heatmap_index(neighbour)
            self.assertFalse(self.measure().any())
        self.peaks[2] = 0
        self.assertFalse(self.measure().any())

    def test_ignore_round_and_unrelated_bright_objects(self):
        self.images[2].fill(60)
        cv2.circle(self.images[2], (409, 200), 6, 164, cv2.FILLED)
        cv2.rectangle(self.images[2], (390, 215), (410, 219), 110, cv2.FILLED)
        self.assertFalse(self.measure().any())

    def test_ignore_streak_cut_off_at_image_boundary(self):
        self.images[2].fill(60)
        cv2.rectangle(self.images[2], (0, 198), (20, 202), 110, cv2.FILLED)
        self.peaks[1, 1, :2] = heatmap_index([10, 200])
        self.peaks[2, 0, :2] = heatmap_index([44, 200])
        self.assertFalse(self.measure().any())


if __name__ == '__main__':
    unittest.main()
