"""Select measured candidates over a source-timed sequence in 512 x 288 coordinates.

Rows contain x, y, selection rank, peak, box, transient brightness, source slot
and initial path length. The rank is an internal ordering, never a probability.
"""
import math
from typing import NamedTuple

import numpy as np

from .flights import connect_to_net, extend_wide_descent, recover_arcs, restrict_court, trim_switches


class Candidate(NamedTuple):
    x: float                  # for linking in the stabilised view
    y: float
    peak: float
    box: float
    brightness: float
    slot: int                 # first 4 slots are TrackNet, remaining slots are YOLO
    pixel: np.ndarray         # for display in the original view

    def point(self, rank, length=0):
        return [*self.pixel, rank, self.peak, self.box, self.brightness, self.slot, length]

    def supported(self):
        return self.brightness >= 34 or (self.peak >= .2 and self.box >= .25)


def distance(a, b):
    return np.hypot(a[:, :, None, 0]-b[:, None, :, 0], a[:, :, None, 1]-b[:, None, :, 1])


def proposals(peaks, boxes, spots, camera):
    """Keep separate targets. Combine the votes of detectors that agree on location."""
    separation = distance(peaks, boxes)
    votes = np.where(separation <= 4.6, boxes[:, None, :, 2], 0).max(2)
    box = np.concatenate([votes, boxes[:, :, 2]], axis=1)
    peak = np.concatenate([peaks[:, :, 2], np.zeros_like(boxes[:, :, 2])], axis=1)
    xy = np.concatenate([peaks[:, :, :2], boxes[:, :, :2]], axis=1)
    light = np.zeros_like(box)
    for start in range(0, len(xy), 1024):
        span = slice(start, start+1024)
        nearby = distance(xy[span], spots[span]) < 4
        light[span] = np.where(nearby, spots[span, None, :, 2], 0).max(2)
    valid = ((peak >= .5)
             | ((peak >= .20) & ((box >= .18) | (light >= 36)))
             | ((peak == 0) & ((box >= .55) | ((box >= .18) & (light >= 34)))))
    valid[:, 4:] &= ~((separation < 4.6) & valid[:, :4, None]).any(1)
    fixed = xy if camera is None else (
        xy @ camera[:, :2, :2].transpose(0, 2, 1) + camera[:, None, :2, 2])
    return [[Candidate(float(fixed[i, j, 0]), float(fixed[i, j, 1]), float(peak[i, j]),
                       float(box[i, j]), float(light[i, j]), j, xy[i, j])
             for j in np.flatnonzero(mask)] for i, mask in enumerate(valid)]


def keep_path(track, path, time):
    """Competing paths may overlap. Prefer the more strongly supported path."""
    start, origin = path[0]
    end = path[-1][0]
    duration = time[end]-time[start]
    n = len(path)
    if n < 5 or duration < .13:
        return
    travel = max(math.hypot(p.x-origin.x, p.y-origin.y) for _, p in path)
    if travel < 13 or travel/duration < 34:
        return
    strong = sum(p.peak >= .50 for _, p in path)
    paired = sum(p.box >= .24 and p.peak > .2 for _, p in path)
    moving = sum(p.brightness >= 34 for _, p in path)
    support = sum(p.brightness >= 34 or (p.box >= .24 and p.peak > .2) for _, p in path)
    if n < 6 and (paired < 2 or moving < 3):
        return
    if support < max(3, n*.36) or (strong < 3 and paired < 2 and moving < n*.72):
        return
    if moving < 2 and paired < 4:
        return
    rank = (strong + paired + moving + n*.5)/(end-start+1) + min(1, n/18)*.45
    for frame, point in path:
        if rank > track[frame, 2]:
            track[frame] = point.point(rank, n)


def link(options, time, changes):
    """Link candidates through up to two missing frames, leaving those frames blank."""
    track = np.zeros((len(time), 8))
    paths = []
    for frame, points in enumerate(options):
        if frame and (time[frame]-time[frame-1] > .09 or changes[frame] > 21):
            for path in paths:
                keep_path(track, path, time)
            paths = []
        choices = []
        for index, path in enumerate(paths):
            i, last = path[-1]
            dt = time[frame]-time[i]
            if dt > .12 or frame-i > 3:
                continue
            for j, point in enumerate(points):
                dx, dy = point.x-last.x, point.y-last.y
                step = math.hypot(dx, dy)
                if not 5 <= step/dt <= 1000:
                    continue
                error = step*.11
                if len(path) > 1:
                    k, before = path[-2]
                    ratio = dt/(time[i]-time[k])
                    ex, ey = ratio*(last.x-before.x), ratio*(last.y-before.y)
                    error = math.hypot(dx-ex, dy-ey)
                    if error > 2.3 + .25*step + 1.3*(frame-i-1) + .75*max(0, ratio-1):
                        continue
                    if dx*ex + dy*ey < 0 and step > 2:
                        continue
                support = point.peak + point.box + min(point.brightness/80, 1)
                cost = error + (frame-i-1)*1.65 - .3*support - .35*min(8, len(path))
                choices.append((cost, index, j))
        used, assigned = set(), set()
        for _, index, j in sorted(choices):
            if index in used or j in assigned:
                continue
            paths[index].append((frame, points[j]))
            used.add(index)
            assigned.add(j)
        continuing = []
        for path in paths:
            end = path[-1][0]
            if frame-end >= 3 or time[frame]-time[end] > .12:
                keep_path(track, path, time)
            else:
                continuing.append(path)
        paths = continuing + [[(frame, p)] for j, p in enumerate(points) if j not in assigned]
    for path in paths:
        keep_path(track, path, time)
    return track


def short_paths(track, options, view, time, changes):
    """Reconsider quick directional runs just before or after a contact."""
    for i in range(1, len(time)-1):
        if (track[i, 2] or not view[i-1:i+2].all() or time[i+1]-time[i-1] > .09
                or changes[i:i+2].max() > 21):
            continue
        best, choice = 0, None
        for centre in options[i]:
            if centre.peak < .5 and centre.box < .35:
                continue
            if centre.brightness < 34 and (centre.peak < .25 or centre.box < .24):
                continue
            for a in options[i-1]:
                dx, dy = centre.x-a.x, centre.y-a.y
                left = math.hypot(dx, dy)
                if not 1.3 <= left <= 41:
                    continue
                for b in options[i+1]:
                    ex, ey = b.x-centre.x, b.y-centre.y
                    right = math.hypot(ex, ey)
                    if not 1.3 <= right <= 41:
                        continue
                    if math.hypot(dx+ex, dy+ey) < 6 or dx*ex+dy*ey < left*right*.52:
                        continue
                    error = math.hypot(dx-ex, dy-ey)
                    if error > 2.8 + .38*max(left, right):
                        continue
                    trio = (a, centre, b)
                    support = sum(p.supported() for p in trio)
                    strong = sum(p.peak >= .50 for p in trio)
                    moving = sum(p.brightness >= 34 for p in trio)
                    if support < 2 or strong < 1 or (strong < 2 and moving < 3):
                        continue
                    if not moving and not all(p.box >= .25 for p in trio):
                        continue
                    score = support + strong - error/(2+max(left, right))
                    if score > best:
                        best, choice = score, trio
        if choice:
            for j, point in enumerate(choice, i-1):
                if not track[j, 2]:
                    track[j] = point.point(.9)


def recover_nearby(track, options, time, changes, view, camera):
    """Look for observations near projected flight from either direction."""
    def fixed(xy, i):
        if camera is None:
            return xy
        return camera[i, :2, :2] @ xy + camera[i, :2, 2]

    for direction in (1, -1):
        order = range(2, len(time)) if direction == 1 else range(len(time)-3, -1, -1)
        for i in order:
            j, k = i-direction, i-2*direction
            if track[i, 2] or not view[i] or not track[j, 2] or not track[k, 2]:
                continue
            if changes[min(i, k)+1:max(i, k)+1].max() > 21:
                continue
            dt, duration = (time[i]-time[j])*direction, (time[j]-time[k])*direction
            if not .01 < dt < .05 or not .01 < duration < .05:
                continue
            a, b = fixed(track[k, :2], k), fixed(track[j, :2], j)
            delta = (b-a)*dt/duration
            speed = math.hypot(*delta)
            if not .95 < speed < 43:
                continue
            pred = b + delta
            best, cost = None, math.inf
            for p in options[i]:
                distance = math.hypot(p.x-pred[0], p.y-pred[1])
                if distance > min(8, 2.4+.3*speed):
                    continue
                if (p.x-b[0])*delta[0] + (p.y-b[1])*delta[1] < .2*speed*speed:
                    continue
                if p.brightness < 34 and p.box < .24 and (p.peak < .50 or track[j, 2] < .7):
                    continue
                penalty = distance-.55*(p.peak+p.box)
                if penalty < cost:
                    best, cost = p, penalty
            if best:
                track[i] = best.point(.65)

    indices = np.flatnonzero(track[:, 2])
    for a, b in zip(indices, indices[1:]):
        duration = time[b]-time[a]
        if (not 2 <= b-a <= 5 or duration > .18
                or not view[a:b+1].all() or changes[a+1:b+1].max() > 21):
            continue
        left, right = fixed(track[a, :2], a), fixed(track[b, :2], b)
        if not 28 < math.hypot(*(right-left))/duration < 960:
            continue
        for i in range(a+1, b):
            pred = left + (right-left)*((time[i]-time[a])/duration)
            best, limit = None, 4.8
            for p in options[i]:
                error = math.hypot(p.x-pred[0], p.y-pred[1])
                if error < limit:
                    best, limit = p, error
            if best:
                track[i] = best.point(.56)
                continue
    indices = np.flatnonzero(track[:, 2])
    for group in np.split(indices, np.flatnonzero(np.diff(indices) > 2)+1):
        if len(group) < 4:
            track[group] = 0


def stabilize(xy, camera):
    if camera is None:
        return xy
    return np.einsum('ijk,ik->ij', camera[:, :2, :2], xy) + camera[:, :2, 2]


def sustained_peaks(track, peaks, boxes, spots, time, view, changes, camera):
    """Allow slow motion and repeated screen frames near a corroborated detection."""
    xy = peaks[:, 0, :2]
    direct = (peaks[:, 0, 4] == .5) & view
    nearby = np.linalg.norm(xy[:, None, :]-boxes[:, :, :2], axis=2) < 4.4
    votes = np.where(nearby, boxes[:, :, 2], 0).max(1)
    nearby = np.linalg.norm(xy[:, None, :]-spots[:, :, :2], axis=2) < 4.
    light = np.where(nearby, spots[:, :, 2], 0).max(1)
    fixed = stabilize(xy, camera)
    steps = np.linalg.norm(np.diff(fixed, axis=0), axis=1)
    boundary = (~direct[:-1] | ~direct[1:] | (np.diff(time) > .09)
                | (steps > 41) | (changes[1:] > 21))
    for run in np.split(np.arange(len(time)), np.flatnonzero(boundary)+1):
        if len(run) < 4:
            continue
        travel = np.linalg.norm(np.ptp(fixed[run], axis=0))
        if travel < 14 or travel/(time[run[-1]]-time[run[0]]) < 32:
            continue
        paired, moving = np.sum(votes[run] >= .24), np.sum(light[run] >= 34)
        if paired + moving < max(2, len(run)*.32) or (not paired and (moving < 5 or travel < 26)):
            continue
        if np.median(steps[run[:-1]]) < .7:
            continue
        for j in run:
            if track[j, 2]:
                continue
            span = slice(max(run[0], j-3), min(run[-1], j+3)+1)
            if (votes[span] >= .24).any() or (light[span] >= 34).any():
                if np.linalg.norm(np.ptp(fixed[span], axis=0)) >= 4:
                    track[j] = [*xy[j], .81, peaks[j, 0, 2], votes[j], light[j], 0, 0]


def prune(track, time, camera):
    """Remove stationary and very short fragments, splitting at implausible jumps."""
    fixed = stabilize(track[:, :2], camera)
    indices = np.flatnonzero(track[:, 2])
    dt = np.diff(time[indices])
    speed = np.linalg.norm(np.diff(fixed[indices], axis=0), axis=1)/np.maximum(dt, .0001)
    for group in np.split(indices, np.flatnonzero((dt > .119) | (speed > 1210))+1):
        n = len(group)
        if not n:
            continue
        travel = np.linalg.norm(np.ptp(fixed[group], axis=0))
        strong = np.sum(track[group, 3] >= .5)
        votes = np.sum(track[group, 4] >= .25)
        moving = np.sum(track[group, 5] >= 34)
        if (n < 5 or travel < 13 or (strong < .58*n and votes < 3)
                or (not votes and (travel < 26 or moving < 4)) or (strong < 3 and votes < .65*n)):
            track[group] = 0
            continue
        for j in (group[0], group[-1]):
            if track[j, 3] < .5 and track[j, 4] < .35:
                track[j] = 0


def select(cache):
    """Treat cuts, camera loss and time gaps as hard boundaries for *all* passes."""
    time, changes, view = cache['time'], cache['changes'], cache['view']
    if time.ndim != 1 or not np.isfinite(time).all() or (np.diff(time) <= 0).any():
        raise ValueError('Expected increasing finite source times')
    peaks, boxes, spots = (cache[key] for key in ('tracknet', 'yolo', 'transients'))
    camera = cache['camera']
    out = np.zeros((len(time), 8))
    edges = np.flatnonzero((changes[1:] > 21) | (np.diff(time) > .09) | (view[1:] != view[:-1]))+1
    for start, end in zip(np.r_[0, edges], np.r_[edges, len(time)]):
        if end-start < 5 or not view[start]:
            continue
        # Bound the size of the Python candidate lists for long, uncut matches.
        # Neighbouring chunks see some identical context but only write their own frames.
        for first in range(start, end, 8192):
            last = min(end, first+8192)
            left, right = max(start, first-96), min(end, last+96)
            span = slice(left, right)
            t, ok, diff = time[span], view[span], changes[span]
            motion = camera[span] if camera.size else None
            p, y, m = (a[span].copy() for a in (peaks, boxes, spots))
            if 'streaks' in cache:
                streaks = cache['streaks'][span]
                measured = streaks[:, :, 2] > 0
                p[:, :, :2][measured] = streaks[:, :, :2][measured]
                m = np.concatenate((m, streaks), axis=1)
            marked = motion is None and cache.get('net') is not None
            if marked:
                primary = p[:, 0, :3].copy()
            restrict_court((p, y, m), cache['bounds'])
            if marked:
                connect_to_net(p, y, t, cache['net'])
            options = proposals(p, y, m, motion)
            track = link(options, t, diff)
            short_paths(track, options, ok, t, diff)
            recover_nearby(track, options, t, diff, ok, motion)
            sustained_peaks(track, p, y, m, t, ok, diff, motion)
            prune(track, t, motion)
            recover_arcs(track, p, t, ok, diff, motion)
            trim_switches(track)
            if marked:
                extend_wide_descent(track, primary, p, spots[span], t, cache['bounds'])
            out[first:last] = track[first-left:last-left]
    return out
