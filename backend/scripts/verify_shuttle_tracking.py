"""Offline coverage and compatibility checks. Run without weights, a GPU or cloud credentials."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shuttle_tracking import ShuttleTracker, restore_track, replay_sources, VERSION
from shuttle_tracking.flights import recover_arcs, trim_switches
from shuttle_tracking.evidence import heatmap_peaks, court_bounds, main_view
from shuttle_tracking.selector import select
from modal_supabase_processor import raw_inference_from_skeleton_frames


class TrackingTests(unittest.TestCase):
    def setUp(self):
        n = 36
        self.cache = dict(time=np.arange(n)/30, changes=np.zeros(n), view=np.ones(n, bool),
                          tracknet=np.zeros((n, 4, 5)), transients=np.zeros((n, 20, 3)),
                          yolo=np.zeros((n, 6, 3)), bounds=[0., 1.], camera=np.empty(0))
        peaks = self.cache['tracknet']
        peaks[:, 0] = [55, 210, .95, 10, .5]
        peaks[:, 1] = np.c_[180 + 4*np.arange(n), np.tile([72, .7, 5, .5], (n, 1))]
        self.cache['transients'][:, 0, :2] = peaks[:, 1, :2]
        self.cache['transients'][:, 0, 2] = 65

    def test_measured_secondary_beats_static_primary(self):
        z = select(self.cache)
        np.testing.assert_allclose(z[:, :2], self.cache['tracknet'][:, 1, :2])
        self.cache['tracknet'][:, 1] = 0
        self.assertFalse(select(self.cache).any())

    def test_cut_and_missing_peak(self):
        self.cache['view'][9:13] = False
        self.cache['changes'][9] = 50
        self.cache['tracknet'][19] = 0
        self.cache['transients'][19] = 0
        z = select(self.cache)
        self.assertFalse(z[[9, 10, 11, 12, 19]].any())
        self.assertTrue(z[16, 2] and z[23, 2])

    def test_no_path_spanning_a_camera_cut_or_timestamp_gap(self):
        for kind in ('changes', 'time', 'view'):
            cache = {k: np.copy(v) for k, v in self.cache.items()}
            cache['tracknet'][8:] = 0
            cache['yolo'][:8, 0, :2] = cache['tracknet'][:8, 1, :2]
            cache['yolo'][:8, 0, 2] = .85
            if kind == 'changes':
                cache['changes'][4] = 40
            if kind == 'time':
                cache['time'][4:] += .4
            if kind == 'view':
                cache['view'][4] = False
            self.assertFalse(select(cache).any(), kind)

    def test_heatmap_keeps_distinct_centres(self):
        image = np.zeros((288, 512), np.float32)
        image[0:10, 0:11] = .95
        image[68:72, 139:141] = .8
        image[99:101, 206:208] = .99
        image[200:203, 35:38] = .33
        points = heatmap_peaks(image)
        np.testing.assert_allclose(np.array(points)[:, :2], [[139.5, 69.5], [206.5, 99.5], [36, 201]])

    def test_capture_and_source_scale(self):
        tracker = ShuttleTracker(36, 1024, 576, 30)
        background = np.zeros((576, 1024, 3), dtype=np.uint8)
        for j in range(36):
            heatmap = np.zeros((288, 512), np.float32)
            heatmap[210:214, 56:60] = .9
            x = 180+4*j
            heatmap[72, x] = .75
            tracker.heatmap(j, heatmap)
            tracker.observe(j, j/30, background, [{'x': 2*x, 'y': 144, 'confidence': .7}])
        result = tracker.finish(None)
        self.assertEqual(36, len(result))
        self.assertTrue(result[0]['visible'])
        self.assertAlmostEqual(result[0]['x'], 361)
        self.assertAlmostEqual(result[35]['y'], 145)

    def test_sparse_camera_and_invalid_metadata_fall_back(self):
        tracker = ShuttleTracker(10, 512, 288, 30)
        heat = np.zeros((288, 512), np.float32)
        tracker.heatmap(0, heat)
        tracker.observe(0, 0, np.zeros((288, 512, 3), np.uint8), [])
        self.assertIsNone(tracker.finish(None))
        tracker.heatmap(1, heat)
        tracker.observe(1, 0, np.zeros((288, 512, 3), np.uint8), [])
        self.assertIsNone(tracker.finish(None))
        self.assertTrue(tracker.error)

    def test_court_accepts_high_clears_and_degrades_if_invalid(self):
        marks = dict(top_left=[330, 300], top_right=[670, 300], bottom_left=[170, 500],
                     bottom_right=[830, 500], net_left=[268, 350], net_right=[732, 350])
        left, right = court_bounds(marks, 1000)
        self.assertTrue(.05 < left < .21 and .79 < right < .95)
        self.assertEqual((0, 1), court_bounds({'bottom_left': [float('nan')]}, 1000))
        self.assertEqual((0, 1), court_bounds(None, 1000))

    def test_repeated_camera_is_selected_over_a_closeup(self):
        thumbs = np.full((120, 36, 64), 119, np.uint8)
        thumbs[30:80] = 50
        mask = main_view(thumbs, np.r_[0., np.abs(np.diff(thumbs[:, 0, 0].astype(float)))],
                         self.cache['time'][1], None)
        self.assertTrue(mask[1] and mask[118])
        self.assertFalse(mask[56])

    def test_tracknet_delivers_only_real_frames_in_decode_order(self):
        import cv2
        import tempfile
        import torch
        from tracknet.inference import TrackNetInference
        class FakeNet:
            def __call__(self, batch):
                result = torch.zeros((len(batch), 8, 288, 512))
                result[:, :, 90:94, 47:51] = .9
                result[:, :, 56, 115] = .75
                return result
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp)/'fixture.avi')
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 30, (96, 64))
            self.assertTrue(writer.isOpened())
            for i in range(19):
                writer.write(np.full((64, 96, 3), 13*i, np.uint8))
            writer.release()
            inference = TrackNetInference('cpu')
            inference.tracknet = FakeNet()
            collector = ShuttleTracker(19, 96, 64, 30)
            positions = inference.track_video(path, batch_size=2, max_bg_samples=3,
                                              heatmap_callback=collector.heatmap)
            self.assertEqual(len(positions), 19)
            self.assertEqual(collector.heatmaps, 19)
            self.assertIsNone(collector.error)
            self.assertTrue((collector.peaks[:, 1, 0] == 115).all())
            # The original detector still sees the unmodified largest component.
            self.assertAlmostEqual(positions[18]['x'], 48.5*96/512, places=4)

    def test_reject_misaligned_frames_and_legacy_payload(self):
        frames = [dict(frame=i+1, timestamp=i/30) for i in range(5)]
        track = {i: dict(visible=False) for i in range(5)}
        track[1] = dict(x=22., y=70., visible=True, confidence=.9, source='tracknet', timestamp=1/30)
        data = json.loads(json.dumps(dict(shuttle_positions=track, total_frames=5,
                                         shuttle_tracking=VERSION)))
        self.assertEqual(track, restore_track(data, frames, 512, 288))
        self.assertIsNone(restore_track({}, frames, 512, 288))
        with self.assertRaises(ValueError):
            restore_track(data, frames[1:], 512, 288)
        frames[1]['timestamp'] = .10
        with self.assertRaises(ValueError):
            restore_track(data, frames, 512, 288)

    def test_slow_apex_and_partial_trajectory(self):
        n = 27
        z = np.zeros((n, 8))
        x = np.arange(-13, 14)
        p = np.zeros((n, 4, 5))
        p[:, 0, :3] = np.c_[x*3+40, 70+x, np.full(n,.96)]
        p[:, 1, :3] = np.c_[210+x, 30+.19*x**2, np.full(n,.74)]
        z[:, :3] = p[:, 1, :3]
        z[7:20] = 0
        p[11] = 0
        recover_arcs(z, p, np.arange(n)/30, np.ones(n,bool), np.zeros(n), None)
        self.assertFalse(z[11].any())
        self.assertEqual(210, z[13, 0])
        self.assertEqual(1, z[13, 6])

    def test_short_wristband_switch(self):
        z = np.zeros((24, 8))
        z[:, :3] = np.c_[210+np.arange(24), np.full(24, 65.), np.ones(24)]
        z[:6, :2] = np.c_[np.arange(6)+180, np.arange(6)+105]
        trim_switches(z)
        self.assertFalse(z[:6].any())
        self.assertTrue(z[6:, 2].all())


    def test_phase_two_sync_and_no_rejected_box_resurrection(self):
        points = {0: dict(x=42., y=50., visible=True, source='tracknet', confidence=.78),
                  1: dict(x=0., y=0., visible=False),
                  2: dict(x=58., y=50., visible=True, source='yolo', confidence=.51)}
        points = {int(k): v for k,v in json.loads(json.dumps(points)).items()}
        frames = [dict(frame=i+1, timestamp=i/30, players=[], shuttle_position={'x': 80}) for i in range(3)]
        distractor = dict(x=458, y=30, confidence=.99)
        real = dict(x=43, y=50, confidence=.6)
        measurements, boxes = replay_sources(points, {1:[distractor, real], 2:[real], 3:[distractor]}, 512, 288)
        _, poses, _ = raw_inference_from_skeleton_frames(
            frames, 30., 3, 512, 288, 'cloud:a:shuttle-v1', replay_shuttles=measurements, replay_boxes=boxes)
        self.assertEqual([42., None, None], [f.shuttle.x if f.shuttle else None for f in poses])
        self.assertEqual(.78, poses[0].shuttle.confidence)
        self.assertTrue(all(f['shuttle_position'] == {'x': 80} for f in frames))
        self.assertEqual([[43], [], [58]], [[b.x1 for b in f.boxes] for f in poses])
        _, old, _ = raw_inference_from_skeleton_frames(
            frames, 30., 3, 512, 288, 'cloud:a', replay_shuttles={'0': [25., 40.]})
        self.assertEqual(1., old[0].shuttle.confidence)


if __name__ == '__main__':
    unittest.main()
