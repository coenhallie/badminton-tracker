"""Keep measured shuttle paths on the marked court in a 512 x 288 view."""
import math
from typing import NamedTuple, Optional, Tuple

import numpy as np


def restrict_court(proposals, bounds):
    """Discard adjacent courts without excluding shuttles above the net posts."""
    left, right = bounds
    if not 0 <= left < right <= 1:
        raise ValueError("Expected two increasing fractional x boundaries")
    for points in proposals:
        x = points[:, :, 0] / 512
        points[(x < left) | (x > right)] = 0


def _recover_dense_clear(track, peaks, time, left, right):
    """Validate uninterrupted measurements over a long, slow apex.

    Perspective and drag can make long clears asymmetric. Test the detected
    turn and three accepted points on either side together. A quartic checks
    alignment only. Every returned coordinate comes from its own heatmap.
    """
    gap = slice(left+1, right)
    slots = np.argmax(peaks[gap, :, 2], axis=1)
    observed = peaks[np.arange(left+1, right), slots, :3]
    scores = observed[:, 2]
    if (scores < .42).any() or (scores >= .50).mean() < .60:
        return
    points = np.vstack((track[left-2:left+1, :2], observed[:, :2], track[right:right+3, :2]))
    u = time[left-2:right+3] - (time[left]+time[right])/2
    model = np.polynomial.polynomial.polyfit(u, points, 4)
    if not 20 < model[2, 1] < 520:
        return
    fit = np.polynomial.polynomial.polyval(u, model).T
    errors = np.linalg.norm(fit-points, axis=1)
    if errors.max() > 2.5 or np.mean(errors**2) > 1.5:
        return
    y = fit[2:-2, 1]
    apex = y.argmin()
    if (min(y[0], y[-1])-y[apex] < 8 or (np.diff(y[:apex+1]) > 0).any()
            or (np.diff(y[apex:]) < 0).any()):
        return
    track[gap, :2] = observed[:, :2]
    track[gap, 2] = .59
    track[gap, 3] = scores
    track[gap, 4:] = 0
    track[gap, 6] = slots


def recover_arcs(track, peaks, time, visible, changes, camera):
    """Use two reliable flanks to select observed peaks. Never output a fit."""
    def stabilize(points, ids):
        if camera is None:
            return points
        transforms = camera[ids, :2]
        return points @ transforms[:, :, :2].transpose(0, 2, 1) + transforms[:, None, :, 2]

    found = np.flatnonzero(track[:, 2] > 0)
    for left, right in zip(found, found[1:]):
        if not (2 <= right-left <= 80 and left >= 4 and right+4 < len(time)):
            continue
        window = slice(left-4, right+5)
        dt = np.diff(time[window])
        if (not visible[window].all() or changes[left-3:right+5].max() > 21
                or dt.max() > .075 or dt.min() <= 0 or time[right]-time[left] > 1.25):
            continue
        edges = np.r_[left-4:left+1, right:right+5]
        if (track[edges, 2] <= 0).any():
            continue
        if right-left > 19 or time[right]-time[left] > .64:
            if camera is None and right-left >= 11 and time[right]-time[left] >= .3:
                _recover_dense_clear(track, peaks, time, left, right)
            continue
        xy = stabilize(track[edges, None, :2], edges)[:, 0]
        if np.linalg.norm(np.ptp(xy, axis=0)) < 14:
            # At the top of a head-on clear, two short flanks can appear
            # stationary. Look further out only with uninterrupted evidence.
            if left < 8 or right+8 >= len(time):
                continue
            extended = slice(left-8, right+9)
            steps = np.diff(time[extended])
            if (not visible[extended].all() or changes[left-7:right+9].max() > 21
                    or steps.min() <= 0 or steps.max() > .075):
                continue
            edges = np.r_[left-8:left+1, right:right+9]
            if (track[edges, 2] <= 0).any():
                continue
            xy = stabilize(track[edges, None, :2], edges)[:, 0]
            if min(xy[0, 1]-xy[8, 1], xy[-1, 1]-xy[9, 1]) < 6:
                continue
        # Local parabola in time. Require a rise and fall, with the apex in the gap.
        mid = (time[left] + time[right]) / 2
        model = np.polynomial.polynomial.polyfit(time[edges]-mid, xy, 2)
        if not 20 < model[2, 1] < 520:
            continue
        top = mid - model[1, 1] / (2*model[2, 1])
        if not time[left-2] <= top <= time[right+2]:
            continue
        def predict(ids):
            return np.polynomial.polynomial.polyval(time[ids]-mid, model).T
        if np.linalg.norm(predict(edges)-xy, axis=1).max() > 3.6:
            continue
        ids = np.arange(left+1, right)
        candidates = stabilize(peaks[ids, :, :2], ids)
        errors = np.linalg.norm(candidates-predict(ids)[:, None], axis=2)
        errors[peaks[ids, :, 2] < .18] = np.inf
        best = np.argmin(errors, axis=1)
        close = errors.min(axis=1) < 3.8
        strong = peaks[ids, best, 2] >= .50
        if close.mean() < .8 or (strong & close).mean() < .60:
            continue
        for i, j in zip(ids[close], best[close]):
            x, y, score = peaks[i, j, :3]
            track[i] = [x, y, .59, score, 0, 0, j, 0]


def trim_switches(track):
    """Remove a slow, unsupported tip that jumps to a separate moving object."""
    indices = np.flatnonzero(track[:, 2] > 0)
    for group in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
        if len(group) < 7:
            continue
        for order in (group, group[::-1]):
            speed = np.linalg.norm(np.diff(track[order, :2], axis=0), axis=1)
            for i in range(3, min(11, len(order)-3)):
                if speed[i] < 16:
                    continue
                neighbours = max(np.median(speed[:i]), np.median(speed[i+1:i+4]))
                if speed[i] < 3 * neighbours:
                    continue
                tip = order[:i+1]
                if (np.linalg.norm(np.ptp(track[tip, :2], axis=0)) < 13
                        and (track[tip, 4] >= .25).sum() < 2):
                    track[tip] = 0
                    break


class _LinkedPoint(NamedTuple):
    frame: int
    x: float
    y: float
    origin: int  # most recent point inside the net strip
    velocity: Optional[Tuple[float, float]]


def connect_to_net(peaks, boxes, time, net):
    """Filter competing shuttles *before* the strongest path wins.

    A real return from the near back corner can be well outside either post.
    Walk from the net strip in both temporal directions and keep such peaks
    only when they connect to the strip. Each edge needs a measured point;
    do not interpolate across an occlusion or propagate through a camera cut.
    Called on one contiguous, stationary view at a time.
    """
    # Require a short incursion into the court. A neighbouring player can
    # reach the outside of the post in perspective.
    margin = .055*(net[1]-net[0])
    left, right = net[0]+margin, net[1]-margin
    points = np.concatenate((peaks[:, :, :3], boxes), axis=1)
    x = points[:, :, 0]
    inside = (x >= left) & (x <= right)
    candidates = points[:, :, 2] >= .18
    outside = candidates & ~inside
    if not outside.any():
        return
    linked = inside.copy()
    n = len(time)
    for direction in (1, -1):
        active = []
        for i in (range(n) if direction == 1 else reversed(range(n))):
            active = [state for state in active
                      if abs(state.frame-i) <= 3 and abs(time[i]-time[state.frame]) <= .11
                      and abs(time[i]-time[state.origin]) <= 1.15]
            add = []
            for slot in np.flatnonzero(candidates[i]):
                px, py, confidence = points[i, slot]
                if inside[i, slot]:
                    if confidence >= .35:
                        add.append(_LinkedPoint(i, px, py, i, None))
                    continue
                best = None
                for j, a, b, origin, velocity in reversed(active):
                    dt = abs(time[i]-time[j])
                    dx, dy = px-a, py-b
                    step = math.hypot(dx, dy)
                    if step > min(48, 3 + 1320*dt):
                        continue
                    if velocity is not None:
                        vx, vy = velocity
                        expected = math.hypot(vx, vy)*dt
                        error = math.hypot(dx-vx*dt, dy-vy*dt)
                        if error > 2.5 + .42*max(step, expected) + (abs(i-j)-1):
                            # An explosive return can reverse the velocity at
                            # contact. Do not propagate a jump to a second path.
                            if not (abs(i-j) == 1 and expected > 23 and step > 7 and confidence >= .5):
                                continue
                    else:
                        error = .3*step
                    # Prefer the adjacent frame over a longer hop across contact.
                    cost = (abs(i-j), error)
                    if best is None or cost < best[0]:
                        best = (cost, origin, (dx/dt, dy/dt))
                if best is not None:
                    linked[i, slot] = True
                    add.append(_LinkedPoint(i, px, py, best[1], best[2]))
            active.extend(add)
    peaks[~linked[:, :peaks.shape[1]]] = 0
    boxes[~linked[:, peaks.shape[1]:]] = 0


def extend_wide_descent(track, primary, kept, spots, time, bounds):
    """Follow a verified outward descent briefly beyond a marked court filter.

    Only inspect the strongest original peak at the very end of an accepted
    run. Require motion support and stop at the first loss or change of heading.
    The caller separates camera cuts, lost views and discontinuous source time.
    """
    lower, upper = np.asarray(bounds)*512
    active = track[:, 2] > 0
    for end in np.flatnonzero(active[:-1] & ~active[1:]):
        if end < 5 or not active[end-5:end+1].all() or kept[end+1, 0, 2] > 0:
            continue
        x, y = track[end, :2]
        if min(upper-x, x-lower) > 38:
            continue
        side = 1 if x > (lower+upper)/2 else -1
        anchor = track[end-5:end+1, :2]
        steps = np.diff(anchor, axis=0)
        if ((side*steps[:, 0] <= 0).any() or (steps[:, 1] <= 0).any()
                or y-anchor[0, 1] < 14 or side*(x-anchor[0, 0]) < 6):
            continue
        last, velocity = anchor[-1], steps[-1]/(time[end]-time[end-1])
        path = []
        for i in range(end+1, len(time)):
            a, b, score = primary[i, :3]
            dt = time[i]-time[i-1]
            if (active[i] or score < .55 or time[i]-time[end] > .36 or dt > .075
                    or not lower-25 <= a <= upper+25):
                break
            step = primary[i, :2]-last
            if side*step[0] <= 0 or step[1] <= 0:
                break
            if np.linalg.norm(step-velocity*dt) > 2.5+.42*np.linalg.norm(step):
                break
            nearby = np.linalg.norm(spots[i, :, :2]-primary[i, :2], axis=1) < 4
            brightness = spots[i, nearby, 2].max(initial=0.)
            path.append([a, b, .59, score, 0, brightness, 0, 0])
            last, velocity = primary[i, :2], step/dt
        if len(path) >= 4 and sum(p[5] >= 34 for p in path) >= max(3, .6*len(path)):
            track[end+1:end+1+len(path)] = path
