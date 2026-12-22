import assert from 'node:assert/strict'
import test from 'node:test'
import { calibrate, floorPoint, project } from '../src/replay/camera'
import { fitFlight } from '../src/replay/flight'
import { buildReplay, prepareReplay, sampleReplay, videoTrail } from '../src/replay/tracks'
import { presentationTime } from '../src/utils/mediaTime'

// Independent pinhole camera, 12 m behind the net, 4 m up, pitched down.
function image(x: number, y: number, z: number) {
  const distance = (12 - z) * 0.96 + (4 - y) * 0.28
  return [960 + 1220 * x / distance, 540 + 1220 * ((4 - y) * 0.96 - (12 - z) * 0.28) / distance]
}
const floor = (x: number, z: number) => image(x, 0, z)
const marks = {
  top_left: floor(-3.05, -6.7), top_right: floor(3.05, -6.7),
  bottom_left: floor(-3.05, 6.7), bottom_right: floor(3.05, 6.7),
  service_line_near_left: floor(-3.05, -1.98), service_line_near_right: floor(3.05, -1.98),
  service_line_far_left: floor(-3.05, 1.98), service_line_far_right: floor(3.05, 1.98),
  net_left: floor(-3.05, 0), net_right: floor(3.05, 0),
  center_near: floor(0, -1.98), center_far: floor(0, 1.98),
}

test('calibration projects airborne points and maps feet back to metres', () => {
  const camera = calibrate(marks, 1920, 1080)!
  const p = project(camera, { x: -2, y: 3.8, z: 1.2 })
  const [u, v] = image(-2, 3.8, 1.2)
  assert.ok(Math.hypot(p.x - u!, p.y - v!) < 1)
  const [x, y] = floor(1, -4)
  const foot = floorPoint(camera, { x: x!, y: y! })!
  assert.ok(Math.hypot(foot.x - 1, foot.z + 4) < 0.01)
})

test('degenerate calibration cannot produce a replay', () => {
  assert.equal(calibrate({ ...marks, bottom_left: marks.top_left }, 1920, 1080), null)
  assert.equal(calibrate(marks, 0, 0), null)
})

// Reference integration at 6000 Hz, sampled every 1/15 s. Launch velocity
// (5.8, 9, -22) m/s, drag coefficient 0.19 / m. No depth supplied to the fit.
const reference = [
  [-1.6, 1.4, 4], [-1.263, 1.9031, 2.7216], [-0.9973, 2.2604, 1.7139],
  [-0.7775, 2.516, 0.8802], [-0.5897, 2.6939, 0.1678], [-0.4254, 2.8086, -0.4553],
  [-0.2793, 2.8694, -1.0097], [-0.1475, 2.8827, -1.5095], [-0.0275, 2.8531, -1.9645],
  [0.0825, 2.7841, -2.3819], [0.184, 2.6786, -2.7669], [0.278, 2.5388, -3.1236],
  [0.3654, 2.3669, -3.4549], [0.4466, 2.165, -3.7631], [0.5223, 1.9348, -4.05], [0.5927, 1.6785, -4.3172],
]
const observations = reference.map(([x, y, z], i) => {
  const [u, v] = image(x!, y!, z!)
  return { time: i / 15, x: u!, y: v!, players: [] }
})

test('recovers height and depth even with a false detection at the apex', () => {
  const noisy = observations.map((p, i) => i === 7 ? { ...p, x: 40, y: 80 } : p)
  const flight = fitFlight(calibrate(marks, 1920, 1080)!, noisy)
  assert.ok(flight)
  assert.ok(flight.error < 2)
  const middle = flight.points.find(p => Math.abs(p.time - 0.4) < 1e-6)!
  assert.ok(Math.abs(middle.y - 2.8694) < 0.15)
  assert.ok(Math.abs(middle.z + 1.0097) < 0.4)
})

test('too few or stationary detections do not become an invented shot', () => {
  const camera = calibrate(marks, 1920, 1080)!
  assert.equal(fitFlight(camera, observations.slice(0, 3)), null)
  assert.equal(fitFlight(camera, observations.map(p => ({ ...p, x: 930, y: 450 }))), null)
})

const frames = observations.map(({ time, x, y }, i) => ({
  frame: i + 1, timestamp: time + 1 / 15, shuttle_position: { x, y }, players: [],
}))

test('replay follows presentation time, keeps legacy frames aligned and can seek backwards', () => {
  const data = { fps: 15, skeleton_data: frames.filter(f => f.frame !== 5) }
  const replay = buildReplay(prepareReplay(data, marks, 1920, 1080))
  assert.equal(replay.flights.length, 1)
  assert.equal(sampleReplay(replay, 1.5).shuttle, null)
  const frame = sampleReplay(replay, 0.4)
  assert.ok(frame.shuttle && Math.abs(frame.shuttle.z + 1.0097) < 0.4)
  assert.equal(frame.players.length, 0)
  assert.ok(sampleReplay(replay, 0).shuttle)
})

test('a missing section of a rally is blank, even with invisible TrackNet samples', () => {
  const data = { fps: 15, skeleton_data: [], shuttle_positions: Object.fromEntries(observations.map((p, i) =>
    [i, { x: p.x, y: p.y, visible: i < 6 || i > 9 }])) }
  const replay = buildReplay(prepareReplay(data, marks, 1920, 1080))
  assert.equal(sampleReplay(replay, 0.5).shuttle, null)
  assert.ok(sampleReplay(replay, 0.2).shuttle)
})

test('adjacent rallies share neither a flight nor an extrapolated player', () => {
  const [x, y] = floor(1, 3)
  const pose = { player_id: 0, keypoints: [...Array(15).fill(null), { x, y, confidence: 1 }] }
  const data = { fps: 15, skeleton_data: frames.map(f => ({ ...f, players: f.frame < 4 ? [pose] : [] })),
    rallies: [{ id: 1, start_timestamp: 0, end_timestamp: 0.42 }, { id: 2, start_timestamp: 0.58, end_timestamp: 1 }] }
  const replay = buildReplay(prepareReplay(data, marks, 1920, 1080))
  assert.equal(sampleReplay(replay, 0.5).shuttle, null)
  assert.equal(sampleReplay(replay, 0.75).players.length, 0)
  assert.ok(Math.abs(sampleReplay(replay, 0.04).players[0]!.z - 3) < 0.02)
})

test('raw sample times rather than a nominal fps drive irregularly timed positions', () => {
  const data = { fps: 30, skeleton_data: frames.map(f => ({ ...f, timestamp: f.timestamp + 5 })) }
  const replay = buildReplay(prepareReplay(data, marks, 1920, 1080))
  assert.equal(sampleReplay(replay, 0.4).shuttle, null)
  assert.ok(sampleReplay(replay, 5.4).shuttle)
})

test('a return shares its contact with the incoming shot instead of jumping in depth', () => {
  const incoming = frames.map(f => ({ ...f, timestamp: (f.frame - 1) / 15 }))
  const outgoing = [
    [0.7602, 1.9474, -2.8734], [0.8909, 2.1182, -1.7469], [0.9981, 2.2185, -0.8222],
    [1.0892, 2.2633, -0.0372], [1.1683, 2.2614, 0.6451], [1.2383, 2.2186, 1.2484],
    [1.301, 2.1388, 1.7889], [1.3577, 2.0252, 2.2779], [1.4094, 1.8799, 2.7236],
    [1.4568, 1.7049, 3.132], [1.5004, 1.502, 3.5079], [1.5406, 1.2729, 3.8547],
  ].map(([x, y, z], i) => {
    const [u, v] = image(x!, y!, z!)
    return { frame: i + 17, timestamp: 1 + (i + 1) / 15, players: [],
      shuttle_position: { x: Math.round(u!), y: Math.round(v!) } }
  })
  const data = { fps: 15, skeleton_data: [...incoming, ...outgoing] }
  const replay = buildReplay(prepareReplay(data, marks, 1920, 1080))
  assert.equal(replay.flights.length, 2)
  const before = sampleReplay(replay, 0.999).shuttle!, after = sampleReplay(replay, 1.001).shuttle!
  assert.ok(Math.abs(before.z - after.z) < 0.1, `${before.z} -> ${after.z}`)
  assert.ok(Math.abs(after.z + 4.3172) < 0.5)
})

test('an unmarked corner sentinel cannot define the camera', () => {
  const missing = { ...marks, top_left: [0, 0], top_right: [800, 100], bottom_right: [1780, 950], bottom_left: [100, 950] }
  assert.equal(calibrate(missing, 1920, 1080), null)
})

test('zero-based TrackNet and one-based poses align to presentation time with YOLO fallback', () => {
  const track = { 0: { x: 50, y: 350, visible: true }, 1: { x: 80, y: 360, visible: true },
    2: { x: 0, y: 0, visible: false }, 3: { x: 0, y: 0, visible: false } }
  const poses = [0, 0.04, 0.11, 0.16].map((timestamp, i) => ({ timestamp, frame: i + 1, players: [],
    shuttle_position: i === 2 ? { x: 108, y: 380, source: 'yolo' as const } : { x: 80, y: 360, source: 'tracknet' as const } }))
  const input = prepareReplay({ fps: 25, skeleton_data: poses, shuttle_positions: track }, marks, 1920, 1080)
  assert.deepEqual(input.frames.map(f => [f.time, f.shuttle?.x]), [[0, 50], [0.04, 80], [0.11, 108]])
})

test('one off-course detection does not become a return', () => {
  const feet = [[-1.6, 4], [0.6, -4.3]].map(([x, z], id) => {
    const [u, v] = floor(x!, z!)
    return { id, x: u!, y: v! }
  })
  const input = prepareReplay({ fps: 15, skeleton_data: frames }, marks, 1920, 1080)
  input.frames.forEach(f => { f.feet = feet })
  input.frames[4]!.shuttle!.x -= 100
  const replay = buildReplay(input)
  assert.equal(replay.flights.length, 1)
  assert.ok(Math.abs(sampleReplay(replay, 4 / 15).shuttle!.z - 0.1678) < 0.45)
})

test('rejecting bad points cannot leave a trail through a tracking gap', () => {
  const input = prepareReplay({ fps: 15, skeleton_data: frames }, marks, 1920, 1080)
  for (const i of [6, 8]) input.frames[i]!.shuttle = { x: 1220, y: 540 }
  const replay = buildReplay(input)
  for (const { points } of replay.flights) {
    assert.ok(points.every((p, i) => !i || p.time - points[i - 1]!.time <= 0.26))
  }
  assert.equal(sampleReplay(replay, 0.48).shuttle, null)
})

test('player positions stop at the rally boundary even for a short break', () => {
  const input = prepareReplay({ fps: 15, skeleton_data: frames }, marks, 1920, 1080)
  input.rallies = [{id: 1, start: 0, end: 0.42}, {id: 2, start: 0.58, end: 1}]
  const [x,y] = floor(1,3)
  input.frames.forEach(f => {f.feet = [{id: 0, x:x!, y:y!}]})
  assert.equal(sampleReplay(buildReplay(input), 0.5).players.length, 0)
})

test('video and court trails use the selectable rally instead of stale server bounds', () => {
  const data = { fps: 15, skeleton_data: frames, rallies: [{ id: 77, start_timestamp: 3, end_timestamp: 4 }] }
  const replay = buildReplay(prepareReplay(data, marks, 1920, 1080, [
    {id: 4, startTimestamp: 1/15, endTimestamp: 0.49}, {id: 5, startTimestamp: 0.64, endTimestamp: 16/15},
  ]))
  assert.equal(sampleReplay(replay, 0).flight?.rally, 4)
  assert.equal(sampleReplay(replay, 0.7).flight?.rally, 5)
  assert.deepEqual(videoTrail(replay, 0.5, 20), [])
  assert.deepEqual(videoTrail(replay, 0.8, 20).map(p=>p.x), observations.slice(9, 13).map(p=>p.x))
})

test('paused sampling and stepping use the presented frame for variable-rate recordings', () => {
  const timestamps = [0, 0.035, 0.055, 0.126, 0.173]
  assert.equal(presentationTime(timestamps, 0.113, 0, 30), 0.055)
  assert.equal(presentationTime(timestamps, 0.113, 1, 30), 0.126)
  assert.equal(presentationTime(timestamps, 0.113, -1, 30), 0.035)
  assert.equal(presentationTime([], 0.4, 1, 25), 0.44)
})
