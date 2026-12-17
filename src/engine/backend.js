// Backend selection, modelled on Brainchop's: try WebGPU first, else fall back to multi-threaded WASM on the CPU.
import * as ort from 'onnxruntime-web/webgpu'

ort.env.wasm.wasmPaths = new URL('/ort/', self.location.origin).href
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(8, navigator.hardwareConcurrency || 4) : 1
ort.env.logLevel = 'error'

export { ort }

/** Probe what this browser can do. Never throws. */
export async function probeCapabilities() {
  const caps = {
    webgpu: false,
    adapter: null,
    crossOriginIsolated: !!self.crossOriginIsolated,
    threads: ort.env.wasm.numThreads,
  }
  try {
    if (self.navigator?.gpu) {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
      if (adapter) {
        caps.webgpu = true
        const info = adapter.info || {}
        caps.adapter = [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(' ') || 'unknown GPU'
        caps.maxBufferMB = Math.round(adapter.limits.maxBufferSize / 2 ** 20)
      }
    }
  } catch (e) {
    caps.webgpuError = String(e?.message || e)
  }
  return caps
}

/** Decide the backend. settings.backend: auto | webgpu | wasm. The models are always fp32. */
export function chooseBackend(caps, settings) {
  let backend = settings.backend
  if (backend === 'auto') backend = caps.webgpu ? 'webgpu' : 'wasm'
  if (backend === 'webgpu' && !caps.webgpu) throw new Error('WebGPU is not available in this browser.')
  return backend
}

export async function createSession(modelBytes, backend) {
  return ort.InferenceSession.create(modelBytes, {
    executionProviders: [backend],
    graphOptimizationLevel: 'all',
    logSeverityLevel: 3, // hide 'some nodes were assigned to CPU' (shape ops; expected)
  })
}
