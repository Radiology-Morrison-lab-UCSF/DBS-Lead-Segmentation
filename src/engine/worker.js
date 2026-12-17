// Segmentation worker: everything heavy runs here so the viewer stays responsive. The pipeline itself is in
// core.js (shared with the command line, tools/leadseg.mjs); this file connects it to the browser.
//
// main → worker: { type: 'probe' }
//                { type: 'run', file: ArrayBuffer, name, folds: number[], settings }
//                { type: 'leadModel', leadType, diameter }   (fits on the last run's CT + mask)
//                { type: 'setLast', file: ArrayBuffer (CT), mask: ArrayBuffer, name }   → { type: 'setLastDone' }
//                { type: 'deskull', file: ArrayBuffer (CT) }   → { type: 'deskullDone', ct: Uint8Array (.nii), cm3, ms }
// worker → main: { type: 'capabilities', caps }
//                { type: 'progress', stage, progress (0–1), message }
//                { type: 'log', message }
//                { type: 'done', maskNifti: Uint8Array (.nii.gz), stats, timings, backend }
//                { type: 'leadModelDone', leadNifti, leadName, leads, voxels, leadType, diameter, ms }
//                { type: 'error', message }
import { chooseBackend, createSession, ort, probeCapabilities } from './backend.js'
import { loadManifest, loadModelBytes } from './modelCache.js'
import { Engine } from './core.js'

let capsPromise = null
const caps = () => (capsPromise ??= probeCapabilities())

const post = (msg, transfer) => self.postMessage(msg, transfer || [])

let manifest = null
const engine = new Engine({
  ort,
  gpu: self.navigator?.gpu ?? null, // MindGrab on the GPU (its default precision), else on the CPU
  createSession,
  loadModelBytes,
  get manifest() {
    return manifest
  },
  async chooseBackend(settings) {
    const c = await caps()
    const backend = chooseBackend(c, settings)
    return { backend, label: backend === 'webgpu' ? `WebGPU (${c.adapter})` : `WASM CPU, ${c.threads} thread(s)` }
  },
  progress: (stage, progress, message) => post({ type: 'progress', stage, progress, message }),
  log: (message) => post({ type: 'log', message }),
})

self.onmessage = async (ev) => {
  const msg = ev.data
  try {
    if (msg.type === 'probe') post({ type: 'capabilities', caps: await caps() })
    else if (msg.type === 'run') {
      manifest = await loadManifest()
      const { mask, ...done } = await engine.segment(msg.file, msg.name, msg.folds, msg.settings)
      post({ type: 'done', ...done }, [done.maskNifti.buffer])
    } else if (msg.type === 'leadModel') {
      const r = await engine.leadModel(msg.leadType, msg.diameter)
      post({ type: 'leadModelDone', ...r }, [r.leadNifti.buffer])
    } else if (msg.type === 'setLast') {
      await engine.setLast(msg.file, msg.mask, msg.name)
      post({ type: 'setLastDone' })
    } else if (msg.type === 'deskull') {
      const { ct, cm3, ms } = await engine.deskull(msg.file)
      post({ type: 'deskullDone', ct, cm3, ms }, [ct.buffer])
    }
  } catch (e) {
    console.error(e)
    post({ type: 'error', during: msg.type, message: String(e?.message || e) })
  }
}
