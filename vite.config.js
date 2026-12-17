import { createReadStream, existsSync, readdirSync, statSync, copyFileSync, mkdirSync } from 'node:fs'
import { join, resolve, sep } from 'node:path'
import { defineConfig } from 'vite'

const ROOT = resolve(import.meta.dirname)
const ORT_DIST = join(ROOT, 'node_modules/onnxruntime-web/dist')
const MODELS = join(ROOT, 'models')

// Cross-origin isolation lets onnxruntime-web use multi-threaded WASM (the CPU fallback), as on Brainchop.
const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
}

/** Serve /models/* from ./models and /ort/* from onnxruntime-web/dist (dev + preview); copy both on build. */
function staticDirs() {
  const dirs = { '/models/': MODELS, '/ort/': ORT_DIST }
  const types = { '.json': 'application/json', '.onnx': 'application/octet-stream', '.wasm': 'application/wasm', '.mjs': 'text/javascript' }
  const middleware = (req, res, next) => {
    const url = (req.url || '').split('?')[0]
    for (const [prefix, dir] of Object.entries(dirs)) {
      if (!url.startsWith(prefix)) continue
      let file
      try {
        file = join(dir, decodeURIComponent(url.slice(prefix.length)))
      } catch {
        break // malformed %-encoding
      }
      if (!file.startsWith(dir + sep) || !existsSync(file) || !statSync(file).isFile()) break
      const ext = file.slice(file.lastIndexOf('.'))
      res.setHeader('Content-Type', types[ext] || 'application/octet-stream')
      res.setHeader('Content-Length', statSync(file).size)
      for (const [k, v] of Object.entries(isolation)) res.setHeader(k, v)
      res.setHeader('Cross-Origin-Resource-Policy', 'same-origin')
      createReadStream(file).pipe(res)
      return
    }
    next()
  }
  return {
    name: 'dbs-static-dirs',
    configureServer(server) {
      server.middlewares.use(middleware)
    },
    configurePreviewServer(server) {
      server.middlewares.use(middleware)
    },
    // writeBundle, not closeBundle: that one also runs when the dev server stops, and would refill dist/
    writeBundle() {
      const out = join(ROOT, 'dist')
      for (const [prefix, dir] of Object.entries(dirs)) {
        const dest = join(out, prefix)
        mkdirSync(dest, { recursive: true })
        for (const f of readdirSync(dir)) {
          if (prefix === '/ort/' && !/^ort-wasm-simd-threaded\.asyncify\.(wasm|mjs)$/.test(f)) continue // the only pair ORT loads
          if (prefix === '/models/' && !/(\.fp32\.onnx|manifest\.json)$/.test(f)) continue // only the fp32 models are served
          copyFileSync(join(dir, f), join(dest, f))
        }
      }
    },
  }
}

export default defineConfig({
  plugins: [staticDirs()],
  server: { headers: isolation, port: 5173 },
  preview: { headers: isolation, port: 4173 },
  worker: { format: 'es' },
  optimizeDeps: { exclude: ['onnxruntime-web', '@brainchop/core'] },
  build: { target: 'es2022' },
})
