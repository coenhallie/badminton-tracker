import { shallowRef, toRaw, watch } from 'vue'
import type { AnalysisResult, ExtendedCourtKeypoints, Rally } from '@/types/analysis'
import { prepareReplay, type Replay } from '@/replay/tracks'

/** Fit once per recording and calibration. The delayed player-speed update
 * replaces skeleton_data with a new array but leaves the detections intact. */
export function useCourtReplay(
  props: { replayAnalysis?: AnalysisResult; replayRallies?: Rally[]; manualCourtKeypoints?: ExtendedCourtKeypoints | null; viewMode?: string },
  dimensions: () => { width: number; height: number },
) {
  const replay = shallowRef<Replay | null>(null)
  const failed = shallowRef(false)
  watch([
    () => props.replayAnalysis?.video_id,
    () => props.manualCourtKeypoints,
    () => props.replayAnalysis?.video_width || dimensions().width,
    () => props.replayAnalysis?.video_height || dimensions().height,
    () => props.viewMode === '3d',
  ] as const, ([id, marks, width, height, enabled], old, onCleanup) => {
    if (id !== old[0] || marks !== old[1] || width !== old[2] || height !== old[3]) replay.value = null
    const data = props.replayAnalysis
    if (!enabled || !data || !marks || !width || !height || replay.value) return
    failed.value = false
    let worker: Worker | undefined
    const stop = () => {
      worker?.terminate()
      worker = undefined
    }
    onCleanup(stop)
    try {
      worker = new Worker(new URL('../replay/replay.worker.ts', import.meta.url), { type: 'module' })
      worker.onmessage = ({ data }: MessageEvent<Replay>) => {
        if (!worker) return
        replay.value = data
        stop()
      }
      worker.onerror = () => {
        if (worker) failed.value = true
        stop()
      }
      worker.postMessage(prepareReplay(toRaw(data), toRaw(marks), width, height, props.replayRallies))
    } catch {
      failed.value = true
      stop()
    }
  }, { immediate: true })
  return { replay, failed }
}
