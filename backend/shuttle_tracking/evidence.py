"""Compact observations captured during the two existing inference passes."""
import cv2
import numpy as np


def heatmap_peaks(heat):
    """Consider strong connected components before the weaker, distinct ones."""
    high = heat.max()
    peaks = []
    for threshold in (.5, .12, .025):
        if high <= threshold:
            continue
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (heat > threshold).astype('uint8'), connectivity=8)
        for label in sorted(range(1, count), key=lambda j: -stats[j, 4]):
            x, y, width, height, size = stats[label]
            if size > 100:
                continue
            crop = np.s_[y:y+height, x:x+width]
            values = heat[crop] * (labels[crop] == label)
            weight = float(values.sum())
            cx = x + (values.sum(0)*np.arange(width)).sum()/weight
            cy = y + (values.sum(1)*np.arange(height)).sum()/weight
            if any((cx-a)**2+(cy-b)**2 < 16 for a, b, *_ in peaks):
                continue
            peaks.append([cx, cy, values.max(), size, threshold])
            if len(peaks) == 4:
                return peaks
        if len(peaks) >= 3:
            break
    return peaks


def transients(frames):
    """Compact bright changes versus both neighbours two frames away."""
    centre = frames[2][0]
    change = cv2.subtract(centre, cv2.max(frames[0][1], frames[4][1]))
    mask = ((change > 26) & (centre > 134)).astype(np.uint8)
    spots = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if not 3 <= w*h <= 200 or max(w, h) > 22:
            continue
        if x < 3 or y < 3 or x+w >= 957 or y+h >= 537:
            continue
        crop = np.s_[y:y+h, x:x+w]
        peak, white = int(change[crop].max()), int(centre[crop].max())
        area = cv2.countNonZero(mask[crop])
        if peak < 33 or white < 150 or not 3 <= area <= 130:
            continue
        score = (peak+white*.4)*min(1, area/8)*min(1, 70/area)
        spots.append((score, (x+w/2)*512/960, (y+h/2)*288/540, peak))
    return [p[1:] for p in sorted(spots, reverse=True)[:20]]


def camera_step(old, new):
    points = cv2.goodFeaturesToTrack(old, 125, .025, 10)
    if points is None or len(points) < 25:
        return None
    moved, valid, _ = cv2.calcOpticalFlowPyrLK(old, new, points, None, winSize=(15, 15), maxLevel=2)
    if moved is None or valid.sum() < 25:
        return None
    good = valid.ravel() > 0
    transform, inliers = cv2.estimateAffinePartial2D(
        moved[good], points[good], ransacReprojThreshold=1.)
    if transform is None or inliers.sum() < 25 or np.linalg.norm(transform[:, 2]) > 25:
        return None
    return np.vstack([transform, [0, 0, 1]])


def court_bounds(marks, width):
    """Use the marked court's horizontal extent. High clears may reach the top edge."""
    try:
        near = [float(marks[k][0])/width for k in ('bottom_left', 'bottom_right')]
        far = [float(marks[k][0])/width for k in ('top_left', 'top_right')]
        if not all(0 <= a < b <= 1 and b-a > .1 for a, b in (near, far)):
            return 0., 1.
        left, right = min(near[0], far[0]), max(near[1], far[1])
        # A rectangle expanded outwards from the near baseline includes adjacent
        # players. For end-on views use a section between the net and baseline.
        # Only taper when the far baseline is contained inside the near one.
        if near[0] <= far[0] and far[1] <= near[1]:
            inset = .22
            left += inset*(far[0]-near[0])
            right -= inset*(near[1]-far[1])
        else:
            # Oblique view. Avoid chopping off the flight at the camera-side edge.
            margin = .08*(right-left)
            left, right = left-margin, right+margin
        return max(0., left), min(1., right)
    except (KeyError, IndexError, ValueError, TypeError, OverflowError, ZeroDivisionError):
        return 0., 1.


def main_view(thumbs, changes, step, marked_index):
    """Reject broadcast cutaways only with evidence of a recurring fixed view.

    A moving phone with no cuts must never be cropped to its initial framing.
    Prefer the marked camera when it recurs, otherwise use the dominant shot.
    """
    n = len(thumbs)
    all_frames = np.ones(n, bool)
    if n < 3 or np.count_nonzero(changes[1:] > 21) < 2:
        return all_frames
    samples = thumbs[np.linspace(0, n-1, min(100, n), dtype=int)].astype(np.float32)
    scores = [np.count_nonzero(np.abs(samples-ref).mean((1, 2)) < 15) for ref in samples]
    ref = samples[np.argmax(scores)]
    if marked_index is not None and 0 <= marked_index < n:
        marked = thumbs[marked_index].astype(np.float32)
        if (np.abs(samples-marked).mean((1, 2)) < 15).mean() >= .25:
            ref = marked
    mask = np.empty(n, bool)
    for i in range(0, n, 512):
        mask[i:i+512] = np.abs(thumbs[i:i+512]-ref).mean((1, 2)) < 19
    if mask.mean() < .25:
        return all_frames
    segments = np.split(np.arange(n), np.flatnonzero(changes[1:] > 21)+1)
    recurring = sum(len(run)*step >= .5 and mask[run].mean() > .75 for run in segments)
    return mask if recurring >= 2 else all_frames


def net_span(marks, width):
    """Net posts in detector pixels, only for a fixed camera behind one end.

    A near baseline can be much wider than the net. A neighbouring court can
    then be well inside its bounds. Don't infer a centreline for side views,
    crossed taps or the nearly parallel sidelines of a distant camera.
    """
    try:
        far, net, near = [[float(marks[edge+'_'+side][0])/width for side in ('left', 'right')]
                          for edge in ('top', 'net', 'bottom')]
    except (KeyError, TypeError, IndexError, ValueError, OverflowError, ZeroDivisionError):
        return None
    if not (0 <= near[0] <= net[0] <= far[0] < far[1] <= net[1] <= near[1] <= 1):
        return None
    span = net[1]-net[0]
    if far[1]-far[0] < .10 or span < .18 or near[1]-near[0] < 1.23*span:
        return None
    return net[0]*512, net[1]*512
