/** Older analyses start at 1/fps. Current ones use container presentation times. */
export function mediaOffset(frames: { timestamp: number }[]): number {
  if (frames.length < 2) return 0
  const first = frames[0]!.timestamp
  const dt = frames[1]!.timestamp - first
  return first > 0.001 && dt > 0 && Math.abs(first - dt) / dt < 0.2 ? first : 0
}

/** Step by decoded frames, even when frame durations vary. A paused seek
 * between two timestamps displays the earlier presentation frame. */
export function presentationTime(times: number[], time: number, step: number, fps: number): number {
  let lo = 0, hi = times.length
  while (lo < hi) {
    const mid = (lo + hi) >>> 1
    if (times[mid]! <= time + 0.00001) lo = mid + 1
    else hi = mid
  }
  const current = times[lo - 1], target = times[lo - 1 + step]
  if (current == null || target == null || time - current > 0.25 || Math.abs(target - current) > 0.25) {
    return time + step / fps
  }
  return target
}
