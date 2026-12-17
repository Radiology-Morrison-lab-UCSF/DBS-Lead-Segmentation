// Model weights are downloaded once and kept in Cache Storage, keyed by their sha256 from the manifest,
// so later runs load them without touching the network (Brainchop-style "instant second run").

const CACHE = 'dbs-lead-models-v1'

export async function loadManifest(base = '/models/') {
  const r = await fetch(`${base}manifest.json`, { cache: 'no-cache' })
  if (!r.ok) throw new Error(`Could not load ${base}manifest.json (${r.status}). Run tools/python/export_onnx.py first.`)
  return r.json()
}

/**
 * Return the model file as an ArrayBuffer. onProgress(fraction, cached) is called while downloading.
 */
export async function loadModelBytes(file, entry, onProgress, base = '/models/') {
  const url = `${base}${file}`
  const key = `${url}?sha256=${entry.sha256}`
  const cache = self.caches ? await caches.open(CACHE) : null
  if (cache) {
    const hit = await cache.match(key)
    if (hit) {
      onProgress?.(1, true)
      return hit.arrayBuffer()
    }
  }
  const r = await fetch(url, { cache: 'no-store' }) // never an HTTP-cached copy of an older model
  if (!r.ok) throw new Error(`Could not download ${file} (${r.status}).`)
  const total = Number(r.headers.get('content-length')) || entry.bytes || 0
  const reader = r.body.getReader()
  const buf = new Uint8Array(total || entry.bytes)
  let got = 0
  let chunks = null
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    if (!chunks && got + value.length <= buf.length) buf.set(value, got)
    else {
      chunks ??= [buf.subarray(0, got)]
      chunks.push(value)
    }
    got += value.length
    if (total) onProgress?.(Math.min(1, got / total), false)
  }
  const bytes = chunks ? new Uint8Array(await new Blob(chunks).arrayBuffer()) : buf.subarray(0, got)
  // Only the model the manifest names is used (and cached under its hash).
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))
  const hex = Array.from(digest, (b) => b.toString(16).padStart(2, '0')).join('')
  if (hex !== entry.sha256) throw new Error(`${file} does not match models/manifest.json (sha256 ${hex.slice(0, 12)}…, expected ${entry.sha256.slice(0, 12)}…). Reload the page; if it persists, the release folder is incomplete.`)
  if (cache) {
    // Drop older versions of this file, then store this one.
    for (const req of await cache.keys()) {
      if (req.url.includes(url) && !req.url.endsWith(entry.sha256)) await cache.delete(req)
    }
    await cache.put(key, new Response(bytes, { headers: { 'content-type': 'application/octet-stream' } }))
  }
  return bytes.buffer.byteLength === bytes.length ? bytes.buffer : bytes.slice().buffer
}

export async function clearModelCache() {
  if (self.caches) await caches.delete(CACHE)
}
