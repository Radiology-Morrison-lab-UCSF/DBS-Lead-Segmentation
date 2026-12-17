#!/usr/bin/env node
// LeadSeg local server (Node, no dependencies). Serves this folder (and the shared ../models/) on http://127.0.0.1 only, with the
// cross-origin-isolation headers the app's multi-threaded CPU fallback needs, then opens the browser.
//   node serve.mjs [--port 5173] [--no-open] [--which-browser]
// It opens Chrome if installed, else Edge, Brave or Chromium (the app needs WebGPU), else the default browser.
import { createReadStream, existsSync, statSync } from 'node:fs'
import { pipeline } from 'node:stream'
import { createServer } from 'node:http'
import { exec, execFile, execFileSync } from 'node:child_process'
import { extname, join, normalize, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

const ROOT = resolve(fileURLToPath(new URL('.', import.meta.url)))
// The models are shared with the command line and Slicer, one level up (<LeadSeg>/models/); the app is in this folder.
const MODELS = [join(ROOT, 'models'), join(ROOT, '..', 'models')].map((d) => resolve(d)).find((d) => existsSync(d)) ?? join(ROOT, 'models')
const args = process.argv.slice(2)
let port = Number(args[args.indexOf('--port') + 1]) || 5173
const lastPort = port + 26 // if the port is taken, try the next ones up to this
const TYPES = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css',
  '.json': 'application/json', '.wasm': 'application/wasm', '.onnx': 'application/octet-stream',
  '.mz3': 'application/octet-stream', '.svg': 'image/svg+xml', '.png': 'image/png', '.txt': 'text/plain; charset=utf-8',
}
const HEADERS = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
  'Cross-Origin-Resource-Policy': 'same-origin',
  'X-Content-Type-Options': 'nosniff',
}

/** Open url in a WebGPU browser if one is installed; returns its name, or null when the default browser was used. */
function openBrowser(url, dryRun = false) {
  const run = (file, argv) => !dryRun && execFile(file, argv, () => {})
  if (process.platform === 'darwin') {
    for (const app of ['Google Chrome', 'Microsoft Edge', 'Brave Browser', 'Chromium']) {
      try {
        execFileSync('open', ['-Ra', app], { stdio: 'ignore' }) // succeeds only if the app is installed
        run('open', ['-a', app, url])
        return app
      } catch {}
    }
    run('open', [url])
    return null
  }
  if (process.platform === 'win32') {
    const env = process.env
    const candidates = [
      ['Google Chrome', env.ProgramFiles, 'Google\\Chrome\\Application\\chrome.exe'],
      ['Google Chrome', env['ProgramFiles(x86)'], 'Google\\Chrome\\Application\\chrome.exe'],
      ['Google Chrome', env.LOCALAPPDATA, 'Google\\Chrome\\Application\\chrome.exe'],
      ['Microsoft Edge', env['ProgramFiles(x86)'], 'Microsoft\\Edge\\Application\\msedge.exe'],
      ['Microsoft Edge', env.ProgramFiles, 'Microsoft\\Edge\\Application\\msedge.exe'],
    ]
    for (const [name, base, rel] of candidates) {
      const exe = base ? `${base}\\${rel}` : ''
      if (exe && existsSync(exe)) {
        run(exe, [url])
        return name
      }
    }
    if (!dryRun) exec(`start "" "${url}"`, () => {})
    return null
  }
  for (const [name, bin] of [['Google Chrome', 'google-chrome'], ['Chromium', 'chromium'], ['Chromium', 'chromium-browser'], ['Microsoft Edge', 'microsoft-edge']]) {
    try {
      execFileSync('which', [bin], { stdio: 'ignore' })
      run(bin, [url])
      return name
    } catch {}
  }
  run('xdg-open', [url])
  return null
}

if (args.includes('--which-browser')) {
  console.log(openBrowser('http://localhost/', true) ?? 'default browser')
  process.exit(0)
}

const notFound = (res, code = 404, text = 'Not found') => res.writeHead(code, { 'Content-Type': 'text/plain', ...HEADERS }).end(text)

// Answer only requests addressed to this computer by name (blocks DNS-rebinding pages from reading the files).
const LOCAL_HOST = /^(localhost|127\.0\.0\.1)(:\d+)?$/i

const server = createServer((req, res) => {
  if (!LOCAL_HOST.test(req.headers.host || '')) {
    notFound(res, 403, 'Forbidden')
    return
  }
  let path
  try {
    path = decodeURIComponent(new URL(req.url, 'http://x').pathname)
  } catch {
    notFound(res, 400, 'Bad request') // malformed %-encoding
    return
  }
  if (path.endsWith('/')) path += 'index.html'
  const [base, rel] = path.startsWith('/models/') ? [MODELS, path.slice('/models'.length)] : [ROOT, path]
  const file = normalize(join(base, rel))
  let size
  try {
    if (!file.startsWith(base + sep) || !existsSync(file) || !statSync(file).isFile()) throw new Error()
    size = statSync(file).size
  } catch {
    notFound(res)
    return
  }
  res.writeHead(200, {
    'Content-Type': TYPES[extname(file).toLowerCase()] || 'application/octet-stream',
    'Content-Length': size,
    // Only Vite's content-hashed /assets/ files may be cached; models, ORT and the page are always revalidated.
    'Cache-Control': path.startsWith('/assets/') ? 'max-age=3600' : 'no-cache',
    ...HEADERS,
  })
  if (req.method === 'HEAD') res.end()
  else pipeline(createReadStream(file), res, () => {}) // read errors and aborted downloads close both ends
})

server.on('error', (e) => {
  if (e.code === 'EADDRINUSE' && port < lastPort) {
    port++
    server.listen(port, '127.0.0.1')
  } else {
    console.error(e.message)
    process.exit(1)
  }
})
server.on('listening', () => {
  const url = `http://localhost:${port}/`
  console.log(`LeadSeg is running at ${url}  (only this computer can reach it)`)
  console.log('Keep this window open while you use it; close it (or press Ctrl+C) to stop.')
  if (!args.includes('--no-open')) {
    const used = openBrowser(url)
    console.log(used ? `Opened in ${used}.` : 'Opened in your default browser. If that is not Chrome or Edge, copy the address into Chrome or Edge for full speed.')
  }
})
server.listen(port, '127.0.0.1')
