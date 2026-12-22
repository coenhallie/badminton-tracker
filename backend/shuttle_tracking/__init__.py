"""Per-job shuttle measurements. No extra video pass, model or persisted candidate stream."""
from collections import deque
import math

import cv2
import numpy as np

from .evidence import camera_step, court_bounds, heatmap_peaks, main_view, net_span, transients
from tracknet.repeats import Repeats
from .streaks import measure_streaks
from .selector import select


VERSION = 'shuttle-v1'


class ShuttleTracker:
    """Keep compact candidates until the two inference passes can be joined.

    Failure here must not abort the legacy pipeline. Reject partial data instead of
    shifting IDs, filling from InpaintNet or assuming constant frame rate.

    Repeated pictures are dropped before anything is measured, so evidence is held
    per real picture. Callers only ever see source frame numbers.
    """
    def __init__(self, count, width, height, fps):
        if not 5 <= count <= 300_000 or min(width, height) <= 0 or not 12 <= fps <= 65:
            raise ValueError('Unsupported frame count, dimensions or frame rate')
        self.width, self.height, self.fps = width, height, fps
        self.count = count
        self.heatmaps = self.frames = 0
        self.error = None
        self.peaks = np.zeros((count, 4, 5), np.float32)
        self.streaks = np.zeros((count, 4, 3), np.float32)
        self.boxes = np.zeros((count, 6, 3), np.float32)
        self.spots = np.zeros((count, 20, 3), np.float32)
        self.source_times = np.empty(count, np.float64)
        self.times = np.empty(count, np.float64)
        # When each source frame's picture was taken. None without repeated frames.
        self.content_times = None
        self.repeats = Repeats.none(count)
        self.picture = np.arange(count)
        self.changes = np.zeros(count, np.float32)
        self.thumbs = np.empty((count, 18, 32), np.uint8)
        self.camera = np.empty((count, 3, 3))
        self.transform = np.eye(3)
        self.moving = 0
        self.last = None
        self.recent = deque(maxlen=5)
        self.kernel = np.ones((3, 3), np.uint8)

    def repeated(self, repeats):
        """Which source frames show the previous picture again. Call before any evidence."""
        if self.error:
            return
        if len(repeats.mask) != self.count or self.heatmaps or self.frames:
            self.error = f'Repeated frames do not match the video ({len(repeats.mask)}/{self.count})'
            return
        self.repeats = repeats
        self.picture = np.cumsum(~repeats.mask) - 1

    @property
    def pictures(self):
        return int(self.count - self.repeats.mask.sum())

    def heatmap(self, i, heat):
        if self.error:
            return
        try:
            if (i >= self.count or self.repeats.mask[i] or self.picture[i] != self.heatmaps
                    or heat.shape != (288, 512)):
                raise ValueError('Unexpected TrackNet frame or dimensions')
            points = heatmap_peaks(heat)
            if points:
                self.peaks[self.heatmaps, :len(points)] = points
            self.heatmaps += 1
        except Exception as exc:
            self.error = f'heatmap {i}: {exc}'

    def observe(self, i, timestamp, image, detections):
        if self.error:
            return
        try:
            if i != self.frames or i >= self.count or image.shape[:2] != (self.height, self.width):
                raise ValueError('Unexpected video frame or dimensions')
            if not math.isfinite(timestamp) or timestamp < 0 or (i and timestamp <= self.source_times[i-1]):
                raise ValueError('Non-increasing presentation time')
            self.source_times[i] = timestamp
            self.frames += 1
            if self.repeats.mask[i]:
                return
            i = int(self.picture[i])
            self.times[i] = timestamp
            used = 0
            for box in sorted(detections, key=lambda b: -b['confidence']):
                x, y = box['x']*512/self.width, box['y']*288/self.height
                if not (0 <= x < 512 and 0 <= y < 288 and .09 <= box['confidence'] <= 1):
                    continue
                if any((x-u)**2 + (y-v)**2 <= 14 for u, v, _ in self.boxes[i, :used]):
                    continue
                self.boxes[i, used] = [x, y, box['confidence']]
                used += 1
                if used == 6:
                    break

            gray = cv2.cvtColor(cv2.resize(image, (512, 288)), cv2.COLOR_BGR2GRAY)
            self.thumbs[i] = cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA)
            if i:
                self.changes[i] = cv2.absdiff(self.thumbs[i], self.thumbs[i-1]).mean()
                if self.changes[i] > 21 or timestamp-self.times[i-1] > .09:
                    self.transform = np.eye(3)
                    self.recent.clear()
                else:
                    step = camera_step(self.last, gray)
                    if step is not None:
                        self.transform = self.transform @ step
                        if np.linalg.norm(step[:2, 2]) > .18:
                            self.moving += 1
                    elif self.moving > .1*i:
                        self.changes[i] = 22
                        self.transform = np.eye(3)
                        self.recent.clear()
            self.camera[i] = self.transform
            self.last = gray
            large = cv2.cvtColor(cv2.resize(image, (960, 540)), cv2.COLOR_BGR2GRAY)
            self.recent.append((large, cv2.dilate(large, self.kernel)))
            if len(self.recent) == 5:
                measure_streaks(self.recent, self.peaks[i-3:i], self.streaks[i-2])
                bright = transients(self.recent)
                if bright:
                    self.spots[i-2, :len(bright)] = bright
        except Exception as exc:
            self.error = f'detection {i}: {exc}'

    def finish(self, marks):
        if self.error:
            return None
        n = self.pictures
        if self.heatmaps != n or self.frames != self.count:
            self.error = f'Frame counts disagree ({self.heatmaps}/{n}, {self.frames}/{self.count})'
            return None
        try:
            clock = self.repeats.clock(self.source_times)
            times = clock[~self.repeats.mask]
            step = float(np.median(np.diff(times)))
            if not 1/70 <= step <= 1/10:
                raise ValueError('Unexpected presentation clock')
            marked_at = (marks or {}).get('marked_at_s')
            anchor = np.searchsorted(times, float(marked_at)) if marked_at is not None else None
            view = main_view(self.thumbs[:n], self.changes[:n], step, anchor)
            moving = self.moving > .10*n
            # A fixed horizontal crop would discard real flights when the phone pans.
            bounds = (0., 1.) if moving else court_bounds(marks, self.width)
            camera = self.camera[:n] if moving else np.empty(0)
            cache = dict(time=times, changes=self.changes[:n], view=view, camera=camera,
                         net=None if moving else net_span(marks, self.width), streaks=self.streaks[:n],
                         tracknet=self.peaks[:n], yolo=self.boxes[:n], transients=self.spots[:n], bounds=bounds)
            selected = positions(select(cache), self.width, self.height)
            result = {}
            for i in range(self.count):
                point = result[i] = dict(selected[int(self.picture[i])])
                if point['visible']:
                    point['timestamp'] = float(self.source_times[i])
            if self.repeats.mask.any():
                self.content_times = clock
            return result
        except Exception as exc:
            self.error = f'selection: {exc}'
            return None


def positions(track, width, height):
    """Return source pixels only for measured model observations. Never export a rank as confidence."""
    result = {}
    for i, (x, y, rank, peak, box, _, slot, _) in enumerate(track):
        result[i] = {'x': 0., 'y': 0., 'visible': False}
        if rank <= 0 or slot < 0:
            continue
        tn = slot < 4
        confidence = float(peak if tn else box)
        # A heatmap index is a pixel centre. Box centres are continuous coordinates.
        px = float((x + (.5 if tn else 0))*width/512)
        py = float((y + (.5 if tn else 0))*height/288)
        if 0 <= px < width and 0 <= py < height and 0 < confidence <= 1:
            result[i] = dict(x=px, y=py, visible=True, confidence=confidence,
                             source='tracknet' if tn else 'yolo')
    return result


def replay_sources(points, raw_boxes, width, height):
    """Keep the two detectors distinct. Reject off-path boxes even on empty frames."""
    peaks, boxes = {}, {}
    for i, point in points.items():
        if not point['visible']:
            continue
        x, y, confidence = point['x'], point['y'], point['confidence']
        if point['source'] == 'yolo':
            boxes[i+1] = [dict(x=x, y=y, confidence=confidence)]
            continue
        peaks[str(i)] = [x, y, confidence]
        support = [b for b in raw_boxes.get(i+1, ())
                   if math.hypot((x-b['x'])*512/width, (y-b['y'])*288/height) <= 4.6]
        if support:
            boxes[i+1] = [max(support, key=lambda b: b['confidence'])]
    return peaks, boxes


def restore_track(payload, frames, width, height):
    """Accept only an aligned, complete handoff, including retries of completed results."""
    if payload.get('shuttle_tracking') != VERSION:
        return None
    n = payload['total_frames']
    if len(frames) != n or any(frame['frame'] != i+1 for i, frame in enumerate(frames)):
        raise ValueError('Phase 2 frame ordinals do not match Phase 1')
    points = payload['shuttle_positions']
    if not isinstance(points, dict) or len(points) != n:
        raise ValueError('Invalid shuttle payload')
    result = {int(i): point for i, point in points.items()}
    for i, frame in enumerate(frames):
        point = result[i]
        if not point['visible']:
            continue
        if not abs(frame['timestamp']-point['timestamp']) <= .003:
            raise ValueError('Phase 2 presentation times differ from Phase 1')
        if (point['source'] not in ('tracknet', 'yolo') or not 0 < point['confidence'] <= 1
                or not 0 <= point['x'] < width or not 0 <= point['y'] < height):
            raise ValueError('Invalid measured shuttle position')
    return result
