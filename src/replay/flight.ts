import { solveLeastSquares } from '@/utils/homography'
import { atDepth, project, type Camera, type Pixel, type Position } from './camera'

export interface Observation extends Pixel {
  time: number
  players: Position[]
  contact?: Position
}
export interface TimedPoint extends Position { time: number }
export interface Flight {
  points: TimedPoint[]
  error: number // median reprojection distance in source pixels
  weak: boolean
}

// Integrate dv/dt = -k |v| v - g with midpoint steps. The sample intervals
// come from media timestamps, including dropped frames and variable-rate video.
function integrate(params: number[], samples: Observation[]): TimedPoint[] {
  let [x, y, z, vx, vy, vz, drag] = params as [number, number, number, number, number, number, number]
  let previous = samples[0]!.time
  return samples.map(({ time }) => {
    const n = Math.ceil((time - previous) * 120)
    const step = n ? (time - previous) / n : 0
    for (let i = 0; i < n; i++) {
      const half = -0.5 * step * drag * Math.hypot(vx, vy, vz)
      const mx = vx * (1 + half), my = vy * (1 + half) - 4.905 * step, mz = vz * (1 + half)
      const factor = -step * drag * Math.hypot(mx, my, mz)
      x += step * mx
      y += step * my
      z += step * mz
      vx += factor * mx
      vy += factor * my - 9.81 * step
      vz += factor * mz
    }
    previous = time
    return { time, x, y, z }
  })
}

function seed(camera: Camera, first: Observation, last: Observation, side: number) {
  const start = first.players.find(p => side * p.z > 0)
  const end = last.players.find(p => side * p.z < 0)
  const a = atDepth(camera, first, start?.z ?? side * 3.5)
  const b = atDepth(camera, last, end?.z ?? -side * 3.5)
  const dt = last.time - first.time
  const drag = 0.19
  const distance = Math.hypot(b.x - a.x, b.z - a.z)
  // Invert the horizontal drag-only solution to start close to the launch
  // speed. Gravity and the vertical component are included during refinement.
  const speed = Math.expm1(drag * distance) / (drag * distance * dt)
  return [a.x, a.y, a.z, (b.x - a.x) * speed, (b.y - a.y) * speed + 8 * dt, (b.z - a.z) * speed, drag]
}

function reach(point: Position, players: Position[]) {
  if (!players.length) return 0
  const nearest = Math.min(...players.map(p => Math.hypot(point.x - p.x, point.z - p.z)))
  return Math.max(0, nearest - 0.8)
}

function netHeight(path: TimedPoint[]) {
  for (let i = 1; i < path.length; i++) {
    const a = path[i - 1]!, b = path[i]!
    if (a.z * b.z <= 0 && a.z !== b.z) return a.y + (b.y - a.y) * a.z / (a.z - b.z)
  }
  return null
}

function residuals(camera: Camera, samples: Observation[], params: number[]) {
  const path = integrate(params, samples)
  const residual: number[] = []
  const pixelScale = camera.width / 1920
  for (let i = 0; i < samples.length; i++) {
    const p = project(camera, path[i]!), obs = samples[i]!
    const dx = (p.x - obs.x) / pixelScale, dy = (p.y - obs.y) / pixelScale
    // Cauchy loss on distance, not separate x/y gates. A single wrong
    // detection should cost much less than moving the whole flight to it.
    const r2 = (dx * dx + dy * dy) / 144
    const weight = r2 > 1e-9 ? Math.sqrt(Math.log1p(r2) / r2) : 1
    residual.push(dx * weight, dy * weight)
  }
  const a = path[0]!, b = path[path.length - 1]!
  for (const p of [a, b]) {
    residual.push(16 * Math.max(0, Math.abs(p.x) - 3.5), 12 * Math.max(0, Math.abs(p.z) - 7.2),
      30 * Math.max(0, -p.y), 8 * Math.max(0, p.y - 3.5))
  }
  residual.push(6 * reach(a, samples[0]!.players), 3 * reach(b, samples[samples.length - 1]!.players),
    65 * (params[6]! - 0.19), 50 * Math.max(0, 1.53 - (netHeight(path) ?? 2)))
  for (const i of [0, samples.length - 1]) {
    const contact = samples[i]!.contact
    if (contact) {
      const p = path[i]!
      residual.push(80 * (p.x - contact.x), 80 * (p.y - contact.y), 80 * (p.z - contact.z))
    }
  }
  return residual
}

const squared = (a: number[]) => a.reduce((sum, x) => sum + x * x, 0)

// Damped least squares on seven unknowns: start, initial velocity and drag.
// Keep both directions as hypotheses: a rising pixel alone says little about
// whether the shuttle is travelling toward or away from a single camera.
function refine(camera: Camera, samples: Observation[], initial: number[]) {
  let params = initial
  let diff = residuals(camera, samples, params)
  let loss = squared(diff), damping = 0.01
  for (let iter = 0; iter < 22 && Number.isFinite(loss); iter++) {
    const jac = diff.map(() => [] as number[])
    params.forEach((value, j) => {
      const delta = Math.max(1, Math.abs(value)) * 1e-5
      const trial = params.slice()
      trial[j] = value + delta
      const shifted = residuals(camera, samples, trial)
      shifted.forEach((r, i) => jac[i]!.push((r - diff[i]!) / delta))
    })
    const target = diff.map(v => -v)
    const scales = params.map((_, j) => Math.sqrt(damping * (1 + squared(jac.map(row => row[j]!)))))
    scales.forEach((s, i) => {
      jac.push(scales.map((_, j) => i === j ? s : 0))
      target.push(0)
    })
    const change = solveLeastSquares(jac, target)
    if (!change) break
    const trial = params.map((v, i) => v + change[i]!)
    trial[6] = Math.max(0.12, Math.min(0.32, trial[6]!))
    const next = residuals(camera, samples, trial)
    const nextLoss = squared(next)
    if (nextLoss < loss) {
      const improvement = loss - nextLoss
      params = trial
      diff = next
      loss = nextLoss
      damping *= 0.35
      if (improvement < 0.001) break
    } else {
      damping *= 6
    }
  }
  return { params, loss }
}

export function fitFlight(camera: Camera, observations: Observation[]): Flight | null {
  if (observations.length < 5) return null
  const first = observations[0]!, last = observations[observations.length - 1]!
  const duration = last.time - first.time
  if (!(duration >= 0.14 && duration <= 3.2)) return null
  const scale = camera.width / 1920
  if (Math.hypot(first.x - last.x, first.y - last.y) < 24 * scale) return null
  const fits = [1, -1].map(side => refine(camera, observations, seed(camera, first, last, side)))
    .filter(fit => Number.isFinite(fit.loss)).sort((a, b) => a.loss - b.loss)
  const best = fits[0]
  if (!best || Math.hypot(...best.params.slice(3, 6)) > 135) return null
  const points = integrate(best.params, observations)
  if (points.some(p => p.y < -0.18 || p.y > 12 || Math.abs(p.x) > 4.8 || Math.abs(p.z) > 8.6)) return null
  const errors = points.map((p, i) => {
    const q = project(camera, p), obs = observations[i]!
    return Math.hypot(q.x - obs.x, q.y - obs.y)
  }).sort((a, b) => a - b)
  const error = errors[Math.floor(errors.length / 2)]!
  if (error > 14 * scale || errors[Math.floor(errors.length * 0.75)]! > 26 * scale) return null
  const ambiguous = fits[1] && fits[1].loss < best.loss * 1.2 && Math.abs(best.params[2]! - fits[1].params[2]!) > 1
  const crossing = netHeight(points)
  if (crossing !== null && crossing < 1.36) return null
  const weak = camera.approximate || !!ambiguous || error > 6 * scale || observations.length < 9 || duration < 0.4
    || crossing === null || crossing < 1.524 || !observations.some(p => p.players.length)
  return { points, weak, error }
}
