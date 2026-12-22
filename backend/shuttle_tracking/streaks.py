"""Refine TrackNet peaks lying on elongated, transient bright streaks."""
import math

import cv2
import numpy as np


def measure_streaks(frames, peaks, result):
    """Measure blur in the middle of the existing five-frame grayscale window.

    peaks covers the previous, current and following TrackNet frames. Each row
    of the caller's zeroed (4, 3) result matches a slot in the current heatmap.
    Coordinates remain heatmap indices. The third field is image contrast,
    independent of the original model confidence.
    """
    image = frames[2][0]
    for slot, (x, y, confidence, *_) in enumerate(peaks[1]):
        if confidence < .42:
            continue
        # Convert heatmap index to pixel-centre coordinates in the resized gray image.
        px, py = (x+.5)*960/512-.5, (y+.5)*540/288-.5
        x0, y0 = max(0, int(px)-44), max(0, int(py)-44)
        crop = np.s_[y0:int(py)+45, x0:int(px)+45]
        diff = cv2.subtract(image[crop], cv2.max(frames[0][1][crop], frames[4][1][crop]))
        if diff.max() < 31:
            continue
        contours = cv2.findContours(cv2.inRange(diff, 20, 255), cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)[0]
        candidates = []
        for contour in contours:
            left, top, width, height = cv2.boundingRect(contour)
            if (min(left, top) < 1 or left+width >= diff.shape[1] or top+height >= diff.shape[0]
                    or max(width, height) < 8 or max(width, height) > 41
                    or not left-3 <= px-x0 < left+width+3 or not top-3 <= py-y0 < top+height+3):
                continue
            (cx, cy), (w, h), angle = cv2.minAreaRect(contour)
            length, thickness = max(w, h)+1, min(w, h)+1
            if not (9 <= length <= 40 and 2.7 <= thickness <= 10.5 and length >= 1.8*thickness
                    and cv2.contourArea(contour) >= .40*w*h):
                continue
            cx += x0
            cy += y0
            radians = math.radians(angle + (90 if w < h else 0))
            ux, uy = math.cos(radians), math.sin(radians)
            dx, dy = px-cx, py-cy
            if abs(dx*uy-dy*ux) > max(2.3, .35*thickness) or abs(dx*ux+dy*uy) > length*.54+1:
                continue
            strength = float(diff[top:top+height, left:left+width].max())
            if strength < 31 or image[round(cy), round(cx)] < 80:
                continue
            # Require rapid motion parallel to the streak in an adjacent heatmap.
            aligned = False
            for neighbours in (peaks[0], peaks[2]):
                for nx, ny, score, *_ in neighbours:
                    if score < .42:
                        continue
                    vx, vy = (nx-x)*960/512, (ny-y)*540/288
                    distance = math.hypot(vx, vy)
                    if (max(11., length*.8) <= distance <= min(80., 3*length)
                            and abs(vx*uy-vy*ux) <= .30*distance):
                        aligned = True
                        break
                if aligned:
                    break
            if aligned:
                candidates.append(((cx+.5)*512/960-.5, (cy+.5)*288/540-.5, strength))
        if len(candidates) == 1:
            result[slot] = candidates[0]
