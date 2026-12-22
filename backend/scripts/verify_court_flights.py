"""Offline regressions for two shuttles in view and slow turns at the top of a clear."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shuttle_tracking import ShuttleTracker
from shuttle_tracking.flights import recover_arcs
from shuttle_tracking.selector import select


class CourtFlightTests(unittest.TestCase):
    marks = dict(top_left=[160, 155], top_right=[270, 155], net_left=[145, 175],
                 net_right=[320, 175], bottom_left=[82, 276], bottom_right=[490, 242])

    def recording(self, moving=False):
        n = 64
        tracker = ShuttleTracker(n, 512, 288, 30.)
        tracker.source_times[:] = np.arange(n)/30
        tracker.camera[:] = np.eye(3)
        tracker.heatmaps = tracker.frames = n
        if moving:
            tracker.moving = n
        # A second court fills the right side of the view, still inside the
        # horizontal extent of the target court's near baseline.
        i = np.arange(n)
        tracker.peaks[:, 0, :] = np.c_[380+35*np.sin(i/10), 85+i, np.tile([.95, 8, .5], (n, 1))]
        tracker.boxes[:, 0, :2] = tracker.peaks[:, 0, :2]
        tracker.boxes[:, 0, 2] = .8
        tracker.spots[:, 0, :2] = tracker.peaks[:, 0, :2]
        tracker.spots[:, 0, 2] = 90
        return tracker

    def test_adjacent_rally_does_not_win_during_a_pause(self):
        q = self.recording()
        points = q.finish(self.marks)
        self.assertIsNone(q.error)
        self.assertFalse(any(p['visible'] for p in points.values()))

    def test_weaker_inside_track_wins_and_fast_wide_return_is_kept(self):
        q = self.recording()
        x = np.arange(395, 185, -7)
        q.peaks[:len(x), 1] = np.c_[x, 60+.06*(x-300), np.tile([.69, 5, .5], (len(x), 1))]
        q.spots[:len(x), 1, :2] = q.peaks[:len(x), 1, :2]
        q.spots[:len(x), 1, 2] = 72
        points = q.finish(self.marks)
        self.assertIsNone(q.error)
        for i in range(len(x)):
            self.assertAlmostEqual(x[i]+.5, points[i]['x'])
        self.assertFalse(any(points[i]['visible'] for i in range(len(x)+4, 64)))

    def test_no_fixed_net_filter_on_moving_or_unknown_courts(self):
        for q, marks in [(self.recording(True), self.marks), (self.recording(), None),
                         (self.recording(), dict(self.marks, net_right=[90, 170]))]:
            points = q.finish(marks)
            self.assertIsNone(q.error)
            self.assertTrue(points[5]['visible'])

    def test_slow_vertical_clear_requires_real_measurements_and_both_flanks(self):
        t = np.arange(-15, 16)
        n = len(t)
        p = np.zeros((n, 4, 5))
        p[:, 0, :3] = np.c_[181+.02*t, 80+.12*t*t, np.full(n, .74)]
        p[14] = 0
        z = np.zeros((n, 8))
        z[:, :3] = p[:, 0, :3]
        z[13:18] = 0
        changes = np.zeros(n)
        def recover(samples, source=p):
            recover_arcs(samples, source, t/30., np.ones(n, bool), changes, None)
            return samples
        changes[15] = 31
        self.assertFalse(recover(z.copy())[13:18].any())
        changes[15] = 0
        outside = p.copy()
        outside[13:18, 0, 0] += 9
        self.assertFalse(recover(z.copy(), outside)[13:18].any())
        result = recover(z.copy())
        self.assertFalse(result[14].any())
        self.assertAlmostEqual(result[15, 0], 181.)
        self.assertEqual(np.count_nonzero(result[:, 2]), n-1)


    def test_asymmetric_clear_follows_secondary_peak_when_the_primary_was_filtered(self):
        t = np.arange(-21, 22)/30
        observations = np.c_[245-8*t+9*t**2, 38+72*t**2-60*t**3+132*t**4, np.full(len(t), .54)]
        p = np.zeros((len(t), 4, 5))
        p[:, 0, :3] = observations
        p[29:33, 1, :3] = observations[29:33]
        p[29:33, 0, :3] = 0
        track = np.zeros((len(t), 8))
        track[:, :3] = observations
        track[5:-5] = 0
        recover_arcs(track, p, t, np.ones(len(t), bool), np.zeros(len(t)), None)
        np.testing.assert_array_equal(track[:, :2], observations[:, :2])
        np.testing.assert_array_equal(track[29:33, 6], 1)

    def test_wide_descent_requires_an_established_flight_and_stops_at_loss(self):
        # After crossing the right post this real flight leaves the crop for
        # a few frames. A second shuttle then appears on the adjacent court.
        n = 39
        t = np.arange(n)
        x, y = 240+5*t, 42+.14*(t-10)**2
        for case in ('clear', 'cut', 'reverse', 'weak', 'no_motion', 'unmarked', 'left'):
            with self.subTest(case=case):
                p, m = np.zeros((n, 4, 5)), np.zeros((n, 20, 3))
                p[:, 0, :3] = np.c_[512-x if case == 'left' else x, y, np.full(n, .68)]
                p[33:, 0, :2] = np.c_[435-7*t[:6], 80+t[:6]]
                d = np.zeros(n)
                m[:, 0, :2] = p[:, 0, :2]
                m[:, 0, 2] = 80
                if case == 'cut':
                    d[28] = 30.
                if case == 'reverse':
                    p[28:33, 0, 1] = y[27]-np.arange(1, 6)*4
                if case == 'weak':
                    p[28:, 0, 2] = .28
                if case == 'no_motion':
                    m[28:] = 0
                cache = dict(time=t/30., view=np.ones(n, bool), camera=np.empty(0),
                             tracknet=p, transients=m, changes=d, yolo=np.zeros((n, 6, 3)),
                             bounds=(135/512, 377/512), net=None if case == 'unmarked' else (160, 320))
                z = select(cache)
                self.assertGreater(z[27, 2], 0)
                if case in ('clear', 'left'):
                    np.testing.assert_array_equal(z[28:33, :2], p[28:33, 0, :2])
                    np.testing.assert_array_equal(z[28:33, 3], p[28:33, 0, 2])
                else:
                    self.assertFalse(z[28:33].any())
                self.assertFalse(z[33:].any())

    def test_dense_long_clear_keeps_actual_peaks_across_a_slow_apex(self):
        # The shuttle remains visible for a full second above the players.
        # Motion support vanishes near the turn. Peak offsets are deliberate,
        # so a fitted or interpolated coordinate would fail this assertion.
        t = np.arange(-20, 21) / 30.
        peaks = np.zeros((41, 4, 5))
        peaks[:, 0, :3] = np.c_[220-7*t, 38+95*t**2-32*t**3, np.full(41, .54)]
        peaks[22, 0, 0] += 1.1
        peaks[15, 0, 2] = .48
        for case in ('clean', 'missing', 'weak', 'switch', 'cut', 'view', 'dropped',
                     'long', 'flat', 'one_sided', 'no_anchor', 'moving_camera'):
            with self.subTest(case=case):
                time, p = t.copy(), peaks.copy()
                z = np.zeros((41, 8))
                view = np.ones(41, bool)
                changes = np.zeros(41)
                camera = None
                if case == 'missing':
                    p[20] = 0
                elif case == 'weak':
                    p[5:36, 0, 2] = .43
                elif case == 'switch':
                    p[20, 0, 0] += 11
                elif case == 'cut':
                    changes[25] = 26
                elif case == 'view':
                    view[19] = False
                elif case == 'dropped':
                    time[24:] += .1
                elif case == 'long':
                    time *= 1.6
                elif case == 'flat':
                    p[:, 0, 1] = 45
                elif case == 'one_sided':
                    p[:, 0, 1] = 80+110*t+40*t*t
                elif case == 'moving_camera':
                    camera = np.tile(np.eye(3), (41, 1, 1))
                z[:, :3] = p[:, 0, :3]
                z[5:36] = 0
                if case == 'no_anchor':
                    z[1] = 0
                before = z.copy()
                recover_arcs(z, p, time, view, changes, camera)
                if case == 'clean':
                    np.testing.assert_array_equal(z[:, :2], p[:, 0, :2])
                    np.testing.assert_array_equal(z[5:36, 3], p[5:36, 0, 2])
                    np.testing.assert_array_equal(z[5:36, 6], 0)
                    self.assertTrue((z[5:36, 2] > 0).all())
                else:
                    np.testing.assert_array_equal(z, before)


if __name__ == '__main__':
    unittest.main()
