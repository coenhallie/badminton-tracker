import type { AnalysisResult, BackendRally, ExtendedCourtKeypoints, Rally, SkeletonFrame } from '@/types/analysis'
import { mediaOffset } from '@/utils/mediaTime'
import { atDepth, calibrate, floorPoint, type Camera, type Pixel, type Position } from './camera'
import { fitFlight, type Flight, type Observation, type TimedPoint } from './flight'

interface Detection {
  time: number
  feet: (Pixel & { id: number })[]
  shuttle: Pixel | null
}
interface Window { id: number; start: number; end: number }
export interface ReplayInput {
  marks: ExtendedCourtKeypoints
  width: number
  height: number
  frames: Detection[]
  rallies: Window[]
}
type VideoPoint = Pixel & { time: number }
type PlayerPoint = TimedPoint & { window: number }
export interface ReplayFlight extends Flight { start: number; end: number; rally: number | null; pixels: VideoPoint[] }
export interface Replay {
  players: { id: number; points: PlayerPoint[] }[]
  flights: ReplayFlight[]
  issue?: 'calibration' | 'tracking'
}
export interface ReplayFrame {
  players: (Position & { id: number })[]
  shuttle: Position | null
  flight: ReplayFlight | null
  index: number
}

function playerFeet(frame: SkeletonFrame): Detection['feet'] {
  return (frame.players ?? []).flatMap(player => {
    const id = player.player_id
    const ankles = (player.keypoints ?? []).slice(15, 17).flatMap(k =>
      k && k.confidence >= 0.35 && k.x != null && k.y != null ? [{ x: k.x, y: k.y }] : [])
    if (ankles.length) {
      const a = ankles[0]!, b = ankles[1] ?? a
      return [{ id, x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }]
    }
    const box = frame.badminton_detections?.players?.find(b => b.player_id === id && b.confidence >= 0.5)
    return box ? [{ id, x: box.x, y: box.y + box.height / 2 }] : []
  })
}

type Source = Pick<AnalysisResult, 'skeleton_data' | 'fps' | 'shuttle_positions'> & {
  rallies?: Pick<BackendRally, 'id' | 'start_timestamp' | 'end_timestamp'>[] | null
}

/** Send only coordinates and timing to the worker, never the full pose payload. */
export function prepareReplay(data: Source, marks: ExtendedCourtKeypoints, width: number, height: number,
  timeline: Pick<Rally, 'id' | 'startTimestamp' | 'endTimestamp'>[] = []): ReplayInput {
  const poses = data.skeleton_data ?? [], track = data.shuttle_positions ?? {}
  const offset = mediaOffset(poses)
  const frames: Detection[] = []
  const seen = new Set<number>()
  // The full YOLO loop increments frame_count before recording the pose.
  // TrackNet starts at zero; the YOLO-only phase 1 fallback starts at one.
  const trackBase = track[0] ? 0 : 1
  const poseBase = poses[0]?.frame === 0 ? 0 : 1
  const fps = data.fps > 0 ? data.fps : 30
  function visible(p?: Pixel & { visible?: boolean } | null): Pixel | null {
    if (!p || p.visible === false || !(p.x >= 0 && p.x < width && p.y >= 0 && p.y < height)) return null
    return { x: p.x, y: p.y }
  }
  for (const frame of poses) {
    const time = Number.isFinite(frame.timestamp) ? frame.timestamp - offset : (frame.frame - poseBase) / fps
    const key = frame.frame - poseBase + trackBase
    // The embedded TrackNet copy is indexed by the pose counter in older
    // merged results. Only the persisted track has its original ordinal.
    const embedded = frame.shuttle_position
    const shifted = track[0] && poseBase === 1 && embedded?.source === 'tracknet'
    const shuttle = visible(track[key]) ?? (shifted ? null : visible(embedded))
    const feet = playerFeet(frame)
    seen.add(key)
    if (shuttle || feet.length) frames.push({ time, shuttle, feet })
  }
  for (const key of Object.keys(track)) {
    const frame = Number(key)
    if (seen.has(frame) || !Number.isFinite(frame)) continue
    const shuttle = visible(track[frame])
    if (shuttle) frames.push({ time: (frame - trackBase) / fps, shuttle, feet: [] })
  }
  const windows = timeline.length
    ? timeline.map(r => ({ id: r.id, start: r.startTimestamp - offset, end: r.endTimestamp - offset }))
    : (data.rallies ?? []).map(r => ({ id: r.id, start: r.start_timestamp, end: r.end_timestamp }))
  const rallies = windows.filter(r => r.end > r.start).sort((a, b) => a.start - b.start)
  frames.sort((a, b) => a.time - b.time)
  return { marks, width, height, frames, rallies }
}

const distance = (a: Pixel, b: Pixel) => Math.hypot(a.x - b.x, a.y - b.y)

/** Look for a sudden velocity change rather than just a reversal. At the
 * apex of a clear the image velocity reverses gradually without a contact. */
function contacts(obs: Observation[], scale: number) {
  const changes: { index: number; strength: number }[] = []
  for (let i = 3; i < obs.length - 3; i++) {
    const p = obs[i]!
    let l = i - 1, r = i + 1
    while (l > 0 && p.time - obs[l]!.time < 0.055) l--
    while (r < obs.length - 1 && obs[r]!.time - p.time < 0.055) r++
    const a = obs[l]!, b = obs[r]!
    const vx = (p.x - a.x) / (p.time - a.time), vy = (p.y - a.y) / (p.time - a.time)
    const wx = (b.x - p.x) / (b.time - p.time), wy = (b.y - p.y) / (b.time - p.time)
    const jump = Math.hypot(wx - vx, wy - vy) / scale
    const speed = Math.hypot(vx, vy) * Math.hypot(wx, wy)
    const turn = speed ? (vx * wx + vy * wy) / speed : 1
    if (jump > 360 && (turn < 0.45 || (jump > 850 && turn < 0.88))) {
      changes.push({ index: i, strength: jump * (1.5 - turn) })
    }
  }
  const cuts: number[] = []
  for (const { index } of changes.sort((a, b) => b.strength - a.strength)) {
    if (cuts.every(j => Math.abs(obs[j]!.time - obs[index]!.time) > 0.19)) cuts.push(index)
  }
  return cuts.sort((a, b) => a - b)
}

function fitSequence(camera: Camera, sequence: Observation[], rally: number | null, flights: ReplayFlight[]) {
  if (sequence.length < 5) return
  const scale = camera.width / 1920
  const clean = sequence.filter((p, i) => {
    const a = sequence[i - 1], b = sequence[i + 1]
    if (!a || !b) return true
    const jump = Math.min(distance(a, p), distance(p, b))
    // An isolated excursion and immediate return is a tracking spike. A
    // real contact changes the motion on the following frames as well.
    const prev = sequence[i - 2], next = sequence[i + 2]
    if (prev && next && jump > 40 * scale) {
      const predict = (u: Observation, v: Observation) => {
        const t = (p.time - v.time) / (v.time - u.time)
        return { x: v.x + t * (v.x - u.x), y: v.y + t * (v.y - u.y) }
      }
      const left = predict(prev, a), right = predict(next, b)
      if (distance(left, right) < jump * 0.65 && Math.min(distance(left, p), distance(right, p)) > jump * 0.75) return false
    }
    return jump < 110 * scale || jump < distance(a, b) * 2
  })
  // Removing several bad detections may itself open a long hole. Neither
  // the fit nor the displayed trail should interpolate across it.
  let from = 0
  for (let i = 1; i <= clean.length; i++) {
    if (i < clean.length && clean[i]!.time - clean[i - 1]!.time <= MAX_GAP) continue
    if (i - from >= 5) fitShots(camera, clean.slice(from, i), rally, flights)
    from = i
  }
}

function fitShots(camera: Camera, obs: Observation[], rally: number | null, flights: ReplayFlight[]) {
  const scale = camera.width / 1920
  let start = 0
  const sections: { part: Observation[]; fit: Flight | null; trimStart?: boolean; trimEnd?: boolean }[] = []
  for (const end of [...contacts(obs, scale), obs.length - 1]) {
    const part = obs.slice(start, end + 1)
    start = end
    sections.push({ part, fit: fitFlight(camera, part) })
  }
  // Adjacent flights share a single 3D contact. A small change in pixels
  // can otherwise cause a large jump in depth between independent fits.
  for (let i = 1; i < sections.length; i++) {
    const incoming = sections[i - 1]!.fit, outgoing = sections[i]!.fit
    if (!incoming || !outgoing) continue
    const contact = sections[i]!.part[0]!
    const a = incoming.points[incoming.points.length - 1]!, b = outgoing.points[0]!
    const wa = incoming.points.length / (scale + incoming.error)
    const wb = outgoing.points.length / (scale + outgoing.error)
    if (Math.abs(a.z - b.z) > 2.5) {
      // No supported shared contact. Leave a gap instead of snapping to it.
      sections[i - 1]!.trimEnd = true
      sections[i]!.trimStart = true
    } else {
      contact.contact = atDepth(camera, contact, (a.z * wa + b.z * wb) / (wa + wb))
    }
  }
  for (const section of sections) {
    const { part } = section
    const fit = part.some(p => p.contact) ? fitFlight(camera, part) : section.fit
    if (!fit) continue
    const points = fit.points
    if (section.trimStart) points.shift()
    if (section.trimEnd) points.pop()
    if (section.trimStart || section.trimEnd) fit.weak = true
    const start = points[0]!.time, end = points[points.length - 1]!.time
    const pixels = part.filter(p => p.time >= start && p.time <= end).map(({ time, x, y }) => ({ time, x, y }))
    flights.push({ ...fit, rally, start, end, pixels })
  }
}

const MAX_GAP = 0.26

export function buildReplay(input: ReplayInput): Replay {
  const { marks, width, height, frames, rallies } = input
  const camera = calibrate(marks, width, height)
  if (!camera) return { players: [], flights: [], issue: 'calibration' }
  const tracks = new Map<number, PlayerPoint[]>()
  const flights: ReplayFlight[] = []
  let sequence: Observation[] = [], window = 0
  function flush() {
    fitSequence(camera!, sequence, rallies[window]?.id ?? null, flights)
    sequence = []
  }
  for (const { time, feet, shuttle } of frames) {
    while (window < rallies.length && time > rallies[window]!.end) {
      flush()
      window++
    }
    if (rallies.length && (!rallies[window] || time < rallies[window]!.start)) continue
    const players: Position[] = []
    for (const foot of feet) {
      const p = floorPoint(camera, foot)
      if (!p) continue
      const track = tracks.get(foot.id) ?? []
      track.push({ ...p, time, window })
      tracks.set(foot.id, track)
      players.push(p)
    }
    if (!shuttle) continue
    const last = sequence[sequence.length - 1]
    if (last && time <= last.time) continue
    // Rapid changes either side of a dropout are often a contact hidden
    // by a player. Do not fit both sides of that contact as a single arc.
    if (last && (time - last.time > MAX_GAP ||
      (time - last.time >= 0.13 && distance(last, shuttle) > width * 0.035))) flush()
    sequence.push({ time, ...shuttle, players })
  }
  flush()
  const players = Array.from(tracks, ([id, points]) => ({ id, points }))
  return { players, flights, issue: flights.length ? undefined : 'tracking' }
}

function atOrBefore<T>(list: T[], time: number, key: (item: T) => number) {
  let lo = 0, hi = list.length
  while (lo < hi) {
    const mid = (lo + hi) >>> 1
    if (key(list[mid]!) <= time + 0.00001) lo = mid + 1
    else hi = mid
  }
  return lo - 1
}

function position(points: (TimedPoint & { window?: number })[], time: number): Position | null {
  const i = atOrBefore(points, time, point => point.time)
  const a = points[i], b = points[i + 1]
  if (!a) return null
  if (time - a.time < 0.00001) return a
  if (!b || b.window !== a.window || b.time - a.time > MAX_GAP) return null
  const t = (time - a.time) / (b.time - a.time)
  return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t, z: a.z + (b.z - a.z) * t }
}

/** Only measured pixels from the current flight, up to the displayed frame. */
export function videoTrail(replay: Replay, time: number, limit: number): VideoPoint[] {
  const flight = replay.flights[atOrBefore(replay.flights, time, f => f.start)]
  if (!flight || time > flight.end + 0.00001) return []
  const last = atOrBefore(flight.pixels, time, p => p.time)
  if (last < 0 || time - flight.pixels[last]!.time > 0.00001) return []
  return flight.pixels.slice(Math.max(0, last + 1 - limit), last + 1)
}

export function sampleReplay(replay: Replay, time: number): ReplayFrame {
  const index = atOrBefore(replay.flights, time, f => f.start)
  const found = replay.flights[index]
  const flight = found && time <= found.end + 0.00001 ? found : null
  const players = replay.players.flatMap(({ id, points }) => {
    const p = position(points, time)
    return p ? [{ ...p, id }] : []
  })
  return { index, flight, shuttle: flight ? position(flight.points, time) : null, players }
}
