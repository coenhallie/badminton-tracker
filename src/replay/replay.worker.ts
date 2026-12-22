import { buildReplay, type ReplayInput } from './tracks'

self.onmessage = (event: MessageEvent<ReplayInput>) => {
  self.postMessage(buildReplay(event.data))
}
