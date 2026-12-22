"""Repeated source frames: detection, the content clock and overlapping TrackNet windows.

Runs offline without weights, a GPU or cloud credentials.
"""
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shuttle_tracking import ShuttleTracker, restore_track
from tracknet.inference import TrackNetInference
from tracknet.repeats import Repeats, frame_change, small_grey


def padded(n, period, quiet=8, moving=900):
    """Changed pixels for n frames where every period-th frame repeats its predecessor."""
    rng = np.random.default_rng(3)
    changes = rng.integers(moving // 4, moving, n)
    slots = np.arange(period - 1, n, period)
    changes[slots] = rng.integers(0, quiet + 1, len(slots))
    changes[0] = moving
    return changes, slots


class RepeatTests(unittest.TestCase):
    def test_padded_broadcast_is_found_despite_a_burned_in_counter(self):
        changes, slots = padded(900, 6, quiet=16)
        np.testing.assert_array_equal(np.flatnonzero(Repeats.find(changes).mask), slots)

    def test_real_camera_frames_are_never_repeats(self):
        rng = np.random.default_rng(1)
        self.assertFalse(Repeats.find(rng.integers(100, 600, 900)).mask.any())
        # Only the shuttle moves: a handful of pixels, irregularly.
        self.assertFalse(Repeats.find(rng.integers(6, 30, 900)).mask.any())

    def test_irregular_exact_repeats_are_found_without_inventing_a_cadence(self):
        rng = np.random.default_rng(2)
        changes = rng.integers(200, 900, 600)
        where = np.sort(rng.choice(np.arange(1, 600), 130, replace=False))
        changes[where] = 0
        found = Repeats.find(changes)
        np.testing.assert_array_equal(np.flatnonzero(found.mask), where)
        times = np.arange(600) / 30
        clock = found.clock(times)
        np.testing.assert_allclose(clock[~found.mask], times[~found.mask])

    def test_clock_restores_the_even_spacing_of_the_original_recording(self):
        changes, slots = padded(900, 6)
        found = Repeats.find(changes)
        times = np.arange(900) / 30
        clock = found.clock(times)
        np.testing.assert_allclose(clock[slots], clock[slots - 1])
        np.testing.assert_allclose(np.diff(clock[~found.mask]), 1 / 25, atol=1e-9)
        self.assertLess(np.abs(clock - times).max(), 1 / 30 + 1e-9)

    def test_clock_stays_increasing_where_a_cadence_starts_stops_and_shifts(self):
        parts = [np.full(200, 500), padded(400, 6)[0], np.full(77, 500), padded(303, 5)[0], np.full(50, 0)]
        found = Repeats.find(np.concatenate(parts))
        times = 7 + np.arange(sum(map(len, parts))) / 30
        clock = found.clock(times)
        self.assertTrue((np.diff(clock[~found.mask]) > 0).all())
        repeated = np.flatnonzero(found.mask)
        np.testing.assert_array_equal(clock[repeated], clock[repeated - 1])

    def test_a_video_without_repeats_keeps_its_clock_exactly(self):
        times = np.cumsum(np.r_[0, np.random.default_rng(0).uniform(.02, .05, 299)])
        np.testing.assert_array_equal(Repeats.none(300).clock(times), times)

    def test_change_ignores_compression_noise_but_sees_a_shuttle(self):
        a = np.full((1080, 1920, 3), 90, np.uint8)
        noise = (a + np.random.default_rng(0).integers(-3, 4, a.shape)).astype(np.uint8)
        self.assertEqual(0, frame_change(small_grey(a), small_grey(noise)))
        shuttle = a.copy()
        cv2.circle(shuttle, (700, 300), 7, (250, 250, 250), -1)
        self.assertGreater(frame_change(small_grey(a), small_grey(shuttle)), 3)


class FakeNet:
    """Heatmap value encodes the frame's own brightness, so any index slip shows."""
    def __init__(self, seen=lambda window, slot: .9):
        self.windows = []
        self.seen = seen

    def __call__(self, batch):
        frames = batch[:, 3:].reshape(len(batch), 8, 3, 288, 512)
        level = frames.mean((2, 3, 4))
        self.windows += [w.tolist() for w in (level * 255).round()]
        heat = torch.zeros(len(batch), 8, 288, 512)
        for i in range(len(batch)):
            for j in range(8):
                x = int(round(float(level[i, j]) * 255)) * 2
                heat[i, j, 100:102, x:x+2] = self.seen(len(self.windows) - len(batch) + i, j)
        return heat


class WindowTests(unittest.TestCase):
    def track(self, levels, *seen):
        net = TrackNetInference(device='cpu')
        net.tracknet = FakeNet(*seen)
        heatmaps, found = {}, []
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'v.avi')
            out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'FFV1'), 30, (512, 288))
            self.assertTrue(out.isOpened())
            for level in levels:
                image = np.full((288, 512, 3), level, np.uint8)
                # A dark block of constant size moves with every real picture.
                image[280:, 6*(level-20):6*(level-20)+12] = 0
                out.write(image)
            out.release()
            points = net.track_video(path, batch_size=3, repeats_callback=found.append,
                                     heatmap_callback=lambda i, h: heatmaps.setdefault(i, h.copy()))
        return net.tracknet.windows, points, heatmaps, found[0]

    def test_repeats_never_enter_a_window_and_still_get_a_position(self):
        levels = [20 + i - (i + 1) // 6 for i in range(60)]
        windows, points, heatmaps, found = self.track(levels)
        self.assertEqual(10, found.mask.sum())
        for w in windows:
            self.assertEqual(8, len(set(w)), w)
        self.assertEqual(list(np.flatnonzero(~found.mask)), sorted(heatmaps))
        for i, level in enumerate(levels):
            self.assertAlmostEqual(points[i]['x'], 2 * level + .5, delta=.6)

    def test_windows_overlap_and_every_frame_is_emitted_once_in_order(self):
        windows, points, heatmaps, _ = self.track([20 + i for i in range(41)])
        starts = [w[0] - 20 for w in windows]
        self.assertEqual([*range(0, 33, 2), 33], starts)
        self.assertEqual(list(range(41)), list(heatmaps))
        self.assertEqual(41, len(points))

    def test_a_shuttle_seen_clearly_in_one_window_is_not_diluted_by_the_others(self):
        # Only every fourth window sees anything, as when a shuttle passes a lamp.
        _, _, heatmaps, _ = self.track([20 + i for i in range(40)], lambda window, slot: .9 if window % 4 == 0 else 0.)
        for i in range(32):
            self.assertAlmostEqual(.9, heatmaps[i].max(), places=5, msg=str(i))

    def test_returned_positions_stay_those_of_separate_windows(self):
        # Clip cutting was calibrated on one window per frame. A shuttle that
        # only an extra window sees reaches the tracker, not the clip cutter.
        levels = [20 + i for i in range(43)]
        _, points, heatmaps, _ = self.track(levels, lambda window, slot: 0. if window % 4 == 0 else .9)
        self.assertEqual([False] * 40 + [True] * 3, [points[i]['visible'] for i in range(43)])
        self.assertTrue(all(heatmaps[i].max() > .8 for i in range(2, 43)))

    def test_a_clip_shorter_than_one_window(self):
        windows, points, heatmaps, _ = self.track([20, 30, 40, 50, 60])
        self.assertEqual(1, len(windows))
        self.assertEqual(5, len(points))
        self.assertEqual(5, len(heatmaps))


class TrackerTests(unittest.TestCase):
    def test_selection_runs_on_real_frames_and_is_returned_for_every_source_frame(self):
        n = 72
        changes = np.full(n, 500)
        changes[5::6] = 0
        found = Repeats.find(changes)
        self.assertEqual(12, found.mask.sum())
        tracker = ShuttleTracker(n, 1024, 576, 30)
        tracker.repeated(found)
        image = np.zeros((576, 1024, 3), np.uint8)
        unique = np.cumsum(~found.mask) - 1
        for i in np.flatnonzero(~found.mask):
            heat = np.zeros((288, 512), np.float32)
            heat[72, 100 + 4 * unique[i]] = .9
            tracker.heatmap(i, heat)
        for i in range(n):
            tracker.observe(i, i / 30, image, [dict(x=2 * (100 + 4 * unique[i]), y=144, confidence=.7)])
        result = tracker.finish(None)
        self.assertIsNone(tracker.error)
        self.assertEqual(n, len(result))
        for i in range(n):
            self.assertTrue(result[i]['visible'], i)
            self.assertAlmostEqual(result[i]['x'], 2 * (100 + 4 * unique[i]) + 1)
            self.assertAlmostEqual(result[i]['timestamp'], i / 30)
        np.testing.assert_allclose(np.diff(tracker.content_times[~found.mask]), 1 / 25)
        frames = [dict(frame=i + 1, timestamp=i / 30) for i in range(n)]
        payload = dict(shuttle_tracking='shuttle-v1', total_frames=n, shuttle_positions=result)
        self.assertEqual(n, len(restore_track(payload, frames, 1024, 576)))

    def test_no_repeats_leaves_no_content_clock(self):
        tracker = ShuttleTracker(36, 1024, 576, 30)
        tracker.repeated(Repeats.none(36))
        self.assertIsNone(tracker.content_times)

    def test_a_misaligned_scan_is_rejected(self):
        tracker = ShuttleTracker(36, 1024, 576, 30)
        tracker.repeated(Repeats.none(35))
        self.assertIsNone(tracker.finish(None))
        self.assertIn('35', tracker.error)


if __name__ == '__main__':
    unittest.main()
