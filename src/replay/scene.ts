import * as T from 'three'
import { COURT_DIMENSIONS as court, PLAYER_COLORS } from '@/types/analysis'
import type { Position } from './camera'
import type { Replay, ReplayFrame } from './tracks'

export type View = 'Orbit' | 'Rear' | 'Side' | 'Top'
const width = court.width_doubles, length = court.length
const half = width / 2, baseline = length / 2
const white = 0xe6fff4
const vertical = new T.Vector3(0, 1, 0)
const vector = (p: Position) => new T.Vector3(p.x, p.y, p.z)

function mesh(parent: T.Object3D, geometry: T.BufferGeometry, color: T.ColorRepresentation, opacity = 1) {
  const material = new T.MeshBasicMaterial({ color, opacity, transparent: opacity < 1, depthWrite: opacity === 1 })
  const item = new T.Mesh(geometry, material)
  parent.add(item)
  return item
}

function ring(parent: T.Object3D, radius: number, thickness: number, color: T.ColorRepresentation) {
  const item = mesh(parent, new T.RingGeometry(radius - thickness, radius, 48), color)
  item.rotation.x = -Math.PI / 2
  return item
}

function drawCourt(scene: T.Scene) {
  const grid = new T.GridHelper(44, 44, 0x25414a, 0x1c323b)
  grid.position.y = -0.17
  scene.add(grid)
  function slab(x: number, y: number, z: number, w: number, h: number, l: number, color: number) {
    mesh(scene, new T.BoxGeometry(w, h, l), color).position.set(x, y, z)
  }
  slab(0, -0.095, 0, width + 1.7, 0.12, length + 1.7, 0x083830)
  slab(0, -0.025, 0, width + 1.7, 0.05, length + 1.7, 0x136052)
  slab(0, 0, 0, width, 0.012, length, 0x137463)
  for (let i = 0; i < 12; i += 2) {
    slab(0, 0.007, -baseline + (i + 0.5) * length / 12, width, 0.003, length / 12, 0x147968)
  }
  for (const sign of [-1, 1]) {
    for (const x of [half, court.width_singles / 2]) slab(sign * x, 0.015, 0, 0.04, 0.006, length, white)
    for (const z of [baseline, baseline - court.back_boundary_service, court.service_line]) {
      slab(0, 0.02, sign * z, width, 0.006, 0.04, white)
    }
    slab(0, 0.015, sign * (baseline + court.service_line) / 2, 0.04, 0.006, baseline - court.service_line, white)
    const x = sign * half, h = court.net_height_posts
    slab(x, h / 2, 0, 0.075, h, 0.075, 0xf7c755)
    slab(x, 0.08, 0, 0.25, 0.14, 0.49, 0x142a38)
  }
  const net = mesh(scene, new T.PlaneGeometry(width, 0.76), 0x07161c, 0.42)
  net.material.side = T.DoubleSide
  net.position.y = court.net_height_center - 0.38
  const netLines: number[] = []
  for (let x = -half; x <= half; x += 0.1) netLines.push(x, 0.77, 0, x, 1.53, 0)
  for (let y = 0.8; y <= 1.53; y += 0.1) netLines.push(-half, y, 0, half, y, 0)
  const geometry = new T.BufferGeometry()
  geometry.setAttribute('position', new T.Float32BufferAttribute(netLines, 3))
  scene.add(new T.LineSegments(geometry, new T.LineBasicMaterial({ color: 0x081019, opacity: 0.5, transparent: true })))
  const tape = new T.QuadraticBezierCurve3(new T.Vector3(-half, court.net_height_posts, 0),
    new T.Vector3(0, 2 * court.net_height_center - court.net_height_posts, 0), new T.Vector3(half, court.net_height_posts, 0))
  mesh(scene, new T.TubeGeometry(tape, 32, 0.032, 8), white)
}

function playerMarker(scene: T.Scene, color: string) {
  const group = new T.Group()
  scene.add(group)
  ring(group, 0.42, 0.035, color).position.y = 0.045
  mesh(group, new T.CylinderGeometry(0.3, 0.34, 0.08, 32), 0x092d2b).position.y = 0.085
  mesh(group, new T.CylinderGeometry(0.255, 0.3, 0.13, 32), color).position.y = 0.17
  ring(group, 0.26, 0.032, white).position.y = 0.24
  mesh(group, new T.SphereGeometry(0.145, 24, 16), color).position.y = 0.41
  return group
}

function shuttleMarker(scene: T.Scene) {
  const bird = new T.Group()
  scene.add(bird)
  mesh(bird, new T.SphereGeometry(0.105, 24, 16), 0xffed7d)
  const skirt = mesh(bird, new T.CylinderGeometry(0.125, 0.055, 0.22, 12, 1, true), 0xffffff, 0.92)
  skirt.material.side = T.DoubleSide
  skirt.position.y = 0.18
  const halo = mesh(bird, new T.SphereGeometry(0.19, 16, 12), 0xffed7d, 0.26)
  halo.material.blending = T.AdditiveBlending
  const shadow = ring(scene, 0.19, 0.045, 0xffeb71)
  const line = new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(), new T.Vector3(0, 1, 0)]),
    new T.LineDashedMaterial({ color: 0xffffbc, dashSize: 0.1, gapSize: 0.08, opacity: 0.9, transparent: true }))
  scene.add(line)
  return (p: Position | null, previous: Position | null) => {
    bird.visible = shadow.visible = line.visible = !!p
    if (!p) return
    bird.position.copy(vector(p))
    if (previous) bird.quaternion.setFromUnitVectors(vertical, vector(previous).sub(bird.position).normalize())
    else bird.quaternion.identity()
    shadow.position.set(p.x, 0.05, p.z)
    const attr = line.geometry.getAttribute('position')
    attr.setXYZ(0, p.x, 0.05, p.z)
    attr.setXYZ(1, p.x, p.y, p.z)
    attr.needsUpdate = true
    line.computeLineDistances()
    line.frustumCulled = false
  }
}

// Reuse segment buffers on seeks, including the partial segment ending at
// the current video time. Never draw a chord across a detection gap.
function trail(scene: T.Scene, opacity: number) {
  const material = new T.MeshBasicMaterial({ transparent: true, opacity, depthWrite: false })
  const geometry = new T.CylinderGeometry(0.031, 0.031, 1, 8)
  let path = new T.InstancedMesh(geometry, material, 64)
  scene.add(path)
  const segment = new T.Object3D()
  return (points: Position[], color: number) => {
    if (points.length > path.instanceMatrix.count) {
      scene.remove(path)
      path.dispose()
      path = new T.InstancedMesh(geometry, material, points.length)
      scene.add(path)
    }
    path.frustumCulled = false
    path.count = Math.max(0, points.length - 1)
    material.color.setHex(color)
    for (let i = 0; i < path.count; i++) {
      const a = vector(points[i]!), b = vector(points[i + 1]!)
      segment.position.lerpVectors(a, b, 0.5)
      segment.scale.y = a.distanceTo(b) + 0.012
      segment.quaternion.setFromUnitVectors(vertical, b.sub(a).normalize())
      segment.updateMatrix()
      path.setMatrixAt(i, segment.matrix)
    }
    path.instanceMatrix.needsUpdate = true
  }
}

export function createScene(canvas: HTMLCanvasElement) {
  const renderer = new T.WebGLRenderer({ canvas, alpha: true, antialias: true })
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio))
  const scene = new T.Scene()
  const camera = new T.OrthographicCamera(-10, 10, 5, -5, 0.1, 100)
  drawCourt(scene)
  const bird = shuttleMarker(scene)
  const paths = [1, 0.48, 0.25, 0.13].map(alpha => trail(scene, alpha))
  const players = new Map<number, T.Group>()
  let azimuth = 1.08, elevation = 0.52, zoom = 1, aspect = 1, peak = 4

  function paint() {
    const s = Math.sin(azimuth), c = Math.cos(azimuth), h = Math.sin(elevation), v = Math.cos(elevation)
    const bottom = -(Math.abs(s) * 4 + Math.abs(c) * 7.65) * h
    const top = Math.max(-bottom + v, (peak + 0.4) * v + Math.max(0, -bottom - 1.5) * 0.48)
    const size = Math.max((Math.abs(c) * 8.6 + Math.abs(s) * 15.9) / aspect, top - bottom + 1.2) / zoom
    camera.left = -size * aspect / 2
    camera.right = -camera.left
    camera.top = size / 2
    camera.bottom = -camera.top
    const shift = new T.Vector3(-s * h, v, -c * h).multiplyScalar((top + bottom) / 2)
    camera.position.set(s * v, h, c * v).multiplyScalar(30).add(shift)
    camera.lookAt(shift)
    camera.updateProjectionMatrix()
    renderer.render(scene, camera)
  }

  const observer = new ResizeObserver(() => {
    if (!canvas.clientWidth || !canvas.clientHeight) return
    aspect = canvas.clientWidth / canvas.clientHeight
    renderer.setSize(canvas.clientWidth, canvas.clientHeight, false)
    paint()
  })
  observer.observe(canvas)

  return {
    setView(view: View) {
      azimuth = view === 'Orbit' ? 1.08 : view === 'Rear' ? 0 : Math.PI / 2
      elevation = { Orbit: 0.52, Rear: 0.42, Side: 0.045, Top: Math.PI / 2 - 0.001 }[view]
      zoom = 1
      paint()
    },
    orbit(dx: number, dy: number) {
      azimuth -= dx * 0.009
      elevation = T.MathUtils.clamp(elevation + dy * 0.008, 0.035, Math.PI / 2 - 0.001)
      paint()
    },
    zoom(factor: number) {
      zoom = T.MathUtils.clamp(zoom * factor, 0.65, 3)
      paint()
    },
    update(replay: Replay, frame: ReplayFrame, time: number, history: boolean, displayId: (id: number) => number) {
      for (const group of players.values()) group.visible = false
      for (const p of frame.players) {
        const id = displayId(p.id)
        const marker = players.get(id) ?? playerMarker(scene, PLAYER_COLORS[id] ?? '#9eaaff')
        players.set(id, marker)
        marker.visible = true
        marker.position.set(p.x, 0, p.z)
      }
      peak = 4
      let previous: Position | null = null
      let connected = true
      paths.forEach((draw, age) => {
        const flight = replay.flights[frame.index - age]
        if (age && flight) {
          const next = replay.flights[frame.index - age + 1]!
          connected &&= history && flight.rally === next.rally && next.start - flight.end < 0.25
        }
        if (!connected || !flight || !frame.flight || !frame.shuttle) return draw([], 0)
        const points: Position[] = flight.points.filter(p => p.time < time - 0.00001)
        for (const p of flight.points) peak = Math.max(peak, p.y)
        if (!age) {
          previous = points[points.length - 1] ?? null
          points.push(frame.shuttle)
        }
        draw(points, flight.weak ? 0xffbf66 : age ? 0x71d9ff : 0xf9ff88)
      })
      bird(frame.shuttle, previous)
      paint()
    },
    dispose() {
      observer.disconnect()
      scene.traverse(obj => {
        if (obj instanceof T.InstancedMesh) obj.dispose()
        if (obj instanceof T.Mesh || obj instanceof T.Line) {
          obj.geometry.dispose()
          for (const mat of [obj.material].flat()) mat.dispose()
        }
      })
      renderer.dispose()
    },
  }
}
