#!/usr/bin/env node
// Download the ONNX models listed in models/manifest.json from the GitHub release "Models-v1" into models/,
// and check each one against the manifest's size and sha256. Files already present and correct are skipped.
//
//   node tools/fetch_models.mjs
//   LEADSEG_MODELS_URL=https://.../download/Models-v1 node tools/fetch_models.mjs   # another location
import { createHash } from 'node:crypto'
import { createReadStream, existsSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'

const ROOT = resolve(import.meta.dirname, '..')
const DIR = join(ROOT, 'models')
const BASE = (process.env.LEADSEG_MODELS_URL ||
  'https://github.com/Radiology-Morrison-lab-UCSF/DBS-Lead-Segmentation/releases/download/Models-v1').replace(/\/$/, '')
const { models } = JSON.parse(readFileSync(join(DIR, 'manifest.json'), 'utf8'))

const sha256 = (file) => new Promise((ok, fail) => {
  const h = createHash('sha256')
  createReadStream(file).on('data', (d) => h.update(d)).on('end', () => ok(h.digest('hex'))).on('error', fail)
})
const good = async (file, m) => existsSync(file) && statSync(file).size === m.bytes && (await sha256(file)) === m.sha256

let failed = 0
for (const [name, m] of Object.entries(models)) {
  const file = join(DIR, name)
  if (await good(file, m)) { console.log(`${name}: already there`); continue }
  const url = `${BASE}/${name}`
  console.log(`${name}: downloading ${(m.bytes / 2 ** 20).toFixed(0)} MB from ${url}`)
  try {
    const res = await fetch(url)
    if (!res.ok) throw new Error(`HTTP ${res.status}`)
    const tmp = `${file}.part`
    writeFileSync(tmp, Buffer.from(await res.arrayBuffer()))
    if (!(await good(tmp, m))) { rmSync(tmp); throw new Error('size or sha256 does not match models/manifest.json') }
    renameSync(tmp, file)
    console.log(`${name}: OK`)
  } catch (e) {
    console.error(`${name}: FAILED: ${e.message}`)
    failed++
  }
}
if (failed) { console.error(`${failed} model(s) missing.`); process.exit(1) }
console.log('All models present.')
