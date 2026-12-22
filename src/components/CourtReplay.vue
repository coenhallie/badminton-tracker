<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watchEffect } from 'vue'
import { PLAYER_COLORS } from '@/types/analysis'
import { createScene, type View } from '@/replay/scene'
import { sampleReplay, type Replay } from '@/replay/tracks'

const props = defineProps<{
  replay: Replay | null
  time: number
  failed?: boolean
  displayId: (id: number) => number
  labelFor: (id: number) => string
}>()
const emit = defineEmits<{ seek: [time: number] }>()
const canvas = ref<HTMLCanvasElement>()
const view = ref<View>('Orbit')
const views: View[] = ['Orbit', 'Rear', 'Side', 'Top']
const history = ref(true)
const noGraphics = ref(false)
const frame = computed(() => props.replay && sampleReplay(props.replay, props.time))
const previous = computed(() => (frame.value?.index ?? -1) - (frame.value?.flight ? 1 : 0))
const next = computed(() => (frame.value?.index ?? -1) + 1)
const message = computed(() => {
  if (noGraphics.value) return '3D replay needs WebGL 2. Enable graphics acceleration or try another browser.'
  if (props.failed) return 'Could not reconstruct this match. Reopen 3D Replay to try again.'
  if (!props.replay) return 'Reconstructing shuttle flights…'
  if (props.replay.issue === 'calibration') return 'Check the court corners. This camera angle could not be calibrated.'
  if (props.replay.issue === 'tracking') return 'Not enough shuttle detections to reconstruct a flight.'
  return ''
})
let scene: ReturnType<typeof createScene> | undefined
const pointers = new Map<number, { x: number; y: number }>()
function start(event: PointerEvent) {
  canvas.value?.setPointerCapture(event.pointerId)
  pointers.set(event.pointerId, { x: event.clientX, y: event.clientY })
}
function move(event: PointerEvent) {
  const old = pointers.get(event.pointerId)
  if (!old) return
  const x = event.clientX, y = event.clientY
  const other = Array.from(pointers.values()).find(p => p !== old)
  if (other) {
    const distance = Math.hypot(old.x - other.x, old.y - other.y)
    if (distance) scene?.zoom(Math.hypot(x - other.x, y - other.y) / distance)
  } else {
    view.value = 'Orbit'
    scene?.orbit(x - old.x, y - old.y)
  }
  pointers.set(event.pointerId, { x, y })
}
function preset(key: View) {
  view.value = key
  scene?.setView(key)
}
function jump(index: number) {
  const target = props.replay?.flights[index]
  if (target) emit('seek', target.start)
}
onMounted(() => {
  try {
    scene = createScene(canvas.value!)
  } catch {
    noGraphics.value = true
    return
  }
  watchEffect(() => {
    if (props.replay && frame.value) scene?.update(props.replay, frame.value, props.time, history.value, props.displayId)
  })
})
onBeforeUnmount(() => scene?.dispose())
</script>

<template>
  <section class="court-replay" aria-label="3D court replay">
    <div class="court-toolbar">
      <strong>3D court</strong>
      <div class="cameras" role="group" aria-label="Camera angle">
        <button v-for="key in views" :key="key" :aria-pressed="view === key" @click="preset(key)">{{ key }}</button>
      </div>
      <button title="Show earlier flights" aria-label="Show earlier flights" :aria-pressed="history" @click="history = !history">
        <svg viewBox="0 0 24 24"><circle cx="4" cy="17" r="2"/><circle cx="20" cy="7" r="2"/><path d="M6 17h8a3 3 0 0 0 0-6H9a2 2 0 0 1 0-4h9"/></svg>
      </button>
      <button title="Reset camera" aria-label="Reset camera" @click="preset('Orbit')">
        <svg viewBox="0 0 24 24"><path d="M4 10a8 8 0 1 1 2 8M4 4v6h6"/></svg>
      </button>
    </div>
    <div class="court-stage">
      <canvas ref="canvas" aria-label="Drag to rotate the court. Pinch or scroll to zoom."
        @pointerdown="start" @pointermove="move" @lostpointercapture="pointers.delete($event.pointerId)"
        @wheel.prevent="scene?.zoom(Math.exp(-$event.deltaY * 0.0015))" @dblclick="preset('Orbit')" />
      <span v-if="frame?.flight" class="flight-status" :class="{ weak: frame.flight.weak }">
        {{ frame.flight.weak ? 'Low confidence' : 'Estimated flight' }}
      </span>
      <div v-if="message" role="status" class="court-message" :class="{ small: replay?.issue === 'tracking' && replay.players.length }">{{ message }}</div>
      <div v-else-if="!frame?.flight" class="no-flight">
        <button v-if="next < (replay?.flights.length ?? 0)" @click="jump(next)">
          {{ next ? 'Next tracked flight' : 'Jump to first flight' }} <span aria-hidden="true">→</span>
        </button>
        <span v-else>End of tracked play</span>
      </div>
      <div v-if="!message" class="player-key">
        <span v-for="player in replay?.players" :key="player.id">
          <i :style="{ background: PLAYER_COLORS[displayId(player.id)] }"/>{{ labelFor(player.id) }}
        </span>
      </div>
    </div>
    <div class="flight-readout">
      <button aria-label="Previous flight" :disabled="previous < 0" @click="jump(previous)">‹</button>
      <span v-if="frame?.flight">{{ frame.flight.rally != null ? `Rally ${frame.flight.rally}` : `Flight ${frame.index + 1}` }}</span>
      <span v-else>{{ replay?.flights.length ?? 0 }} flights</span>
      <button aria-label="Next flight" :disabled="next >= (replay?.flights.length ?? 0)" @click="jump(next)">›</button>
      <div class="measure" v-if="frame?.shuttle && frame.flight">
        <span>Height <b>{{ Math.max(0, frame.shuttle.y).toFixed(1) }} m</b></span>
        <span>Flight <b>{{ (frame.flight.end - frame.flight.start).toFixed(2) }} s</b></span>
      </div>
      <span v-else class="tip">Drag to orbit · Scroll to zoom</span>
    </div>
  </section>
</template>

<style scoped>
.court-replay { min-width: 0; background: #101a21; color: #f5faf8; font: 500 13px/1.35 system-ui, sans-serif; container-type: inline-size; }
.court-toolbar, .flight-readout, .cameras, .measure, .player-key { display: flex; align-items: center; }
.court-toolbar, .flight-readout { height: 46px; padding: 0 12px; gap: 5px; }
.court-toolbar strong { font-size: 14px; margin-right: auto; }
.cameras { gap: 2px; padding-right: 8px; margin-right: 3px; border-right: 1px solid #31414b; }
button { display: inline-flex; align-items: center; justify-content: center; background: transparent; border: 0; color: #c0ced7; min-height: 32px; min-width: 30px; padding: 0 8px; cursor: pointer; border-radius: 5px; font: inherit; }
button:disabled { opacity: 0.35; cursor: default; }
button:not(:disabled):hover { background: #23353d; color: white; }
button[aria-pressed=true] { color: #78f0a0; background: #183c31; }
button:focus-visible { outline: 2px solid #7deca1; }
svg { width: 17px; height: 17px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }
.court-stage { position: relative; aspect-ratio: 16/9; background: radial-gradient(ellipse at 50% 38%,#1c3944,#09141d 85%); overflow: hidden; }
canvas { width: 100%; height: 100%; position: absolute; inset: 0; touch-action: none; cursor: grab; }
canvas:active { cursor: grabbing; }
.flight-status, .player-key, .no-flight { position: absolute; left: 12px; top: 10px; color: #dbefdf; font-size: 11px; background: #08151ddb; padding: 4px 8px; border-radius: 5px; pointer-events: none; }
.flight-status.weak { color: #ffc86e; }
.no-flight { padding: 0; pointer-events: auto; }
.no-flight button { color: #93f1af; gap: 8px; font-size: 12px; }
.no-flight > span { display: block; padding: 6px 8px; }
.player-key { top: auto; bottom: 9px; gap: 14px; color: #d0dfe6; max-width: 95%; }
.player-key:empty { display: none; }
.player-key span { text-overflow: ellipsis; overflow: hidden; white-space: nowrap; }
i { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }
.court-message { position: absolute; inset: 0; display: grid; place-items: center; text-align: center; padding: 24px; color: #e1eeee; background: #09131cca; }
.court-message.small { inset: auto 0 0; padding: 6px; font-size: 12px; }
.flight-readout { font-variant-numeric: tabular-nums; }
.flight-readout button { background: #1e2d37; font-size: 22px; }
.flight-readout > span { min-width: 68px; text-align: center; }
.tip, .measure { margin-left: auto; color: #a0b4c0; font-size: 12px; gap: 18px; }
b { color: #effbf6; margin-left: 4px; font-weight: 600; }
@container (max-width: 450px) {
  .court-toolbar, .flight-readout { padding: 0 6px; gap: 3px; }
  .court-toolbar strong { display: none; }
  .cameras { margin-right: auto; border: none; padding-right: 0; }
  button { padding: 0 6px; }
  .measure { gap: 7px; font-size: 11px; }
  .tip { font-size: 10px; }
  .court-stage { aspect-ratio: 1.5; }
}
@container (max-width: 330px) {
  .measure span:last-child, .tip { display: none; }
  button { padding: 0 4px; font-size: 12px; }
}
</style>
