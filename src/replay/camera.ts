import type { ExtendedCourtKeypoints } from '@/types/analysis'
import { COURT_DIMENSIONS as court } from '@/types/analysis'
import { applyHomography, calculateHomography, COURT_KEYPOINT_POSITIONS, invertMatrix3x3 } from '@/utils/homography'

export interface Pixel { x: number; y: number }
export interface Position extends Pixel { z: number }
export interface Camera {
  ground: number[][]
  inverse: number[][]
  up: Position
  width: number
  height: number
  approximate: boolean
}

const names: (keyof ExtendedCourtKeypoints)[] = [
  'top_left', 'top_right', 'bottom_right', 'bottom_left', 'net_left', 'net_right',
  'service_line_near_left', 'service_line_near_right', 'service_line_far_left',
  'service_line_far_right', 'center_near', 'center_far',
]
const floor = COURT_KEYPOINT_POSITIONS.map(p => [p[0]! - court.width_doubles / 2, p[1]! - court.length / 2])

/** Fit the ground first. Optional marks are sometimes on the tape or labelled
 * from the opposite baseline. Only use ones consistent with the four corners. */
export function calibrate(marks: ExtendedCourtKeypoints, width: number, height: number): Camera | null {
  if (!(width > 0 && height > 0)) return null
  const pixels = names.map(name => marks[name])
  // CourtSetup persists [0, 0] for an unmarked point.
  const valid = (p: number[]) => p && Number.isFinite(p[0]) && Number.isFinite(p[1]) && (p[0] !== 0 || p[1] !== 0)
  const corners = pixels.slice(0, 4)
  if (!corners.every(valid)) return null
  for (let i = 0; i < 4; i++) {
    const a = corners[i]!, b = corners[(i + 1) % 4]!, c = corners[(i + 2) % 4]!
    const area = (b[0]! - a[0]!) * (c[1]! - a[1]!) - (b[1]! - a[1]!) * (c[0]! - a[0]!)
    if (area < 0.004 * width * height) return null
  }
  const seed = calculateHomography(floor.slice(0, 4), corners)
  if (!seed) return null
  const indices = floor.flatMap(([x, z], i) => {
    const pred = applyHomography(seed, x!, z!)
    const p = pixels[i]!
    return pred && valid(p) && Math.hypot(pred.x - p[0]!, pred.y - p[1]!) < width * 0.035 ? [i] : []
  })
  const ground = calculateHomography(indices.map(i => floor[i]!), indices.map(i => pixels[i]!))
  if (!ground) return null
  const inverse = invertMatrix3x3(ground)
  if (!inverse) return null

  // With square pixels and a centred principal point, the two ground axes
  // in K^-1 H have equal lengths and are perpendicular. Solve both constraints
  // for f², then recover the missing (vertical) axis by a cross product.
  const cx = width / 2, cy = height / 2
  function axis(i: number) {
    const z = ground![2]![i]!
    return { x: ground![0]![i]! - cx * z, y: ground![1]![i]! - cy * z, z }
  }
  const a = axis(0), b = axis(1)
  const dot = 2 * (a.x * b.x + a.y * b.y), delta = a.x ** 2 + a.y ** 2 - b.x ** 2 - b.y ** 2
  const d = 2 * a.z * b.z, e = a.z ** 2 - b.z ** 2
  const f = Math.sqrt(-(dot * d + delta * e) / (d * d + e * e))
  if (!(f > width * 0.16 && f < width * 6)) return null
  const la = Math.hypot(a.x, a.y, a.z * f), lb = Math.hypot(b.x, b.y, b.z * f)
  const skew = Math.abs(dot + d * f * f) / (2 * la * lb)
  if (skew > 0.18 || Math.abs(la / lb - 1) > 0.18) return null
  const scale = (la + lb) / 2
  const z = (b.x * a.y - b.y * a.x) / (f * scale)
  const up = {
    x: f * (b.y * a.z - b.z * a.y) / scale + cx * z,
    y: f * (b.z * a.x - b.x * a.z) / scale + cy * z,
    z,
  }
  return { ground, inverse, up, width, height, approximate: indices.length < 8 || skew > 0.04 }
}

export function project({ ground: h, up }: Camera, { x, y, z }: Position): Pixel {
  const w = h[2]![0]! * x + h[2]![1]! * z + h[2]![2]! + up.z * y
  return {
    x: (h[0]![0]! * x + h[0]![1]! * z + h[0]![2]! + up.x * y) / w,
    y: (h[1]![0]! * x + h[1]![1]! * z + h[1]![2]! + up.y * y) / w,
  }
}

export function floorPoint(camera: Camera, pixel: Pixel): Position | null {
  const p = applyHomography(camera.inverse, pixel.x, pixel.y)
  return p && Math.abs(p.x) < 5.1 && Math.abs(p.y) < 8.8 ? { x: p.x, y: 0, z: p.y } : null
}

/** Intersect the viewing ray with a trial depth plane, for initialization only. */
export function atDepth({ ground: h, up }: Camera, pixel: Pixel, z: number): Position {
  const a = h[0]![0]! - pixel.x * h[2]![0]!, b = up.x - pixel.x * up.z
  const c = h[1]![0]! - pixel.y * h[2]![0]!, d = up.y - pixel.y * up.z
  const w = h[2]![1]! * z + h[2]![2]!
  const u = pixel.x * w - h[0]![1]! * z - h[0]![2]!
  const v = pixel.y * w - h[1]![1]! * z - h[1]![2]!
  return { x: (u * d - v * b) / (a * d - b * c), y: (v * a - u * c) / (a * d - b * c), z }
}
