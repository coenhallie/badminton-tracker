"""Repeated source frames, and the clock of the recording they were padded from.

A 25 fps broadcast saved at 30 fps shows every fifth picture twice. The copies
carry no motion: they stall a tracker, waste an eighth of a TrackNet window, and
leave the real pictures up to 33 ms away from when they were taken. A physical
flight fitted to those times is wrong by a metre or more.
"""
from dataclasses import dataclass
from typing import List, NamedTuple

import cv2
import numpy as np

WIDTH, HEIGHT = 512, 288
# Grey levels. Re-encoding a repeated picture changes pixels by less.
NOISE = 12
# A shuttle alone changes more pixels than this, even far from the camera.
EXACT = 2
# Frames per cadence decision: five seconds at 30 fps, 15 slots or more.
WINDOW = 150
PERIODS = range(2, 11)
# A real picture must change this many pixels before a quiet slot means anything.
MOVING = 40


class Cadence(NamedTuple):
    """Frames in [start, end) with index % period == phase show the previous picture again."""
    start: int
    end: int
    period: int
    phase: int


def small_grey(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def frame_change(before: np.ndarray, after: np.ndarray) -> int:
    """Number of pixels that changed by more than compression noise."""
    return int(np.count_nonzero(cv2.absdiff(before, after) > NOISE))


def _cadences(changes: np.ndarray) -> List[Cadence]:
    """Find regular padding even when an overlay, such as a counter, changes in every frame."""
    found: List[Cadence] = []
    n = len(changes)
    starts = list(range(0, n - WINDOW + 1, WINDOW)) or [0]
    for k, start in enumerate(starts):
        end = n if k == len(starts) - 1 else start + WINDOW
        frames = np.arange(max(start, 1), end)
        best = None
        for period in PERIODS:
            if len(frames) < 8 * period:
                break
            for phase in range(period):
                slot = frames % period == phase
                moving = np.median(changes[frames[~slot]])
                quiet = np.percentile(changes[frames[slot]], 95)
                if moving < MOVING or quiet > .15 * moving:
                    continue
                if best is None or quiet / moving < best[0]:
                    best = quiet / moving, period, phase
        if best is None:
            continue
        _, period, phase = best
        last = found[-1] if found else None
        if last and last.end == start and (last.period, last.phase) == (period, phase):
            found[-1] = last._replace(end=end)
        else:
            found.append(Cadence(start, end, period, phase))
    return found


@dataclass(frozen=True)
class Repeats:
    """`mask[i]` is true when source frame i shows the picture of frame i-1 again."""
    mask: np.ndarray
    cadences: List[Cadence]

    @staticmethod
    def none(count: int) -> 'Repeats':
        return Repeats(np.zeros(count, bool), [])

    @staticmethod
    def find(changes) -> 'Repeats':
        """`changes[i]` is `frame_change` between frames i-1 and i. The first value is ignored."""
        changes = np.asarray(changes)
        mask = changes <= EXACT
        cadences = _cadences(changes)
        for c in cadences:
            frames = np.arange(c.start, c.end)
            mask[frames[frames % c.period == c.phase]] = True
        mask[:1] = False
        return Repeats(mask, cadences)

    def clock(self, times) -> np.ndarray:
        """When each picture was taken, on the presentation clock. A repeat has its original's time.

        Regular padding is undone by spreading the real pictures of each period
        evenly. Irregular repeats give no such rate, so other pictures keep the
        time at which they are first shown.
        """
        times = np.asarray(times, float)
        clock = times.copy()
        n = len(times)
        for start, end, period, phase in self.cadences:
            step = (times[end-1] - times[start]) / (end-1-start)
            frames = np.arange(start, end)
            # The last picture of a period is shown at the right time. Work back from it.
            back = (phase - 1 - frames) % period
            real = back < period - 1
            clock[frames[real]] = times[frames[real]] + back[real]*step - back[real]*step*period/(period-1)
        for i in np.flatnonzero(self.mask):
            clock[i] = clock[i-1]
        real = np.flatnonzero(~self.mask)
        if n and (np.diff(clock[real]) <= 0).any():
            # Two cadences can meet at an awkward phase. Presentation times are always ordered.
            clock = times.copy()
            for i in np.flatnonzero(self.mask):
                clock[i] = clock[i-1]
        return clock
