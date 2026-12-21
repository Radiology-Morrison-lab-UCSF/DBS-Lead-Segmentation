#!/usr/bin/env node
// LeadSeg on the command line: the same pipeline as the web app (src/engine/core.js), without a browser.
//
//   leadseg                                   asks for the CT or folder and each choice, then runs
//   leadseg CT_OR_FOLDER                      runs straight away with the recommended settings:
//                                             MindGrab deskull, model (fold) 1, fp32, hole fill and gap fill,
//                                             on the CPU, results next to each CT
//   leadseg CT_OR_FOLDER... [options]         the same, changing only what the options say
//   (in the repo: node tools/leadseg.mjs …)
//
// A folder is searched like the app's batch mode: files matching --pattern (default *CT*), case-insensitive,
// skipping hidden files, *_segmentation.* and *.seg.*. Outputs go next to each CT unless --out is given:
//   <ct>[_tag]_segmentation.nii.gz             the lead mask
//   <ct>[_tag]_leadmodel_segmentation.nii.gz   the true-size lead model (with --lead)
//   <ct>_deskulled.nii.gz                      the deskulled CT (with --save-deskulled)
//   leadseg[_tag]_summary.csv                  one row per CT, in --out or the current folder
//
// Options:
//   --folds 1|2|3|4|5|1,2,3,4,5   model (fold) or ensemble                                  [1]
//   --no-deskull                  the CTs are already deskulled (default: MindGrab first)
//   --save-deskulled              also save the deskulled CT
//   --mindgrab auto|builtin|PATH  which MindGrab deskulls: auto uses Brainchop's native program shipped in the lab
//                                 bundle (mindgrab/<system>/) when there is one for this computer, else the built-in one
//                                 (the app's). Native follows --device: cuda → NVIDIA GPU (fp16), webgpu → GPU (fp16),
//                                 cpu → CPU (exact fp32). PATH: a brainchop-mindgrab program to use     [auto]
//   --reuse-deskulled             save the deskulled CT, and use a saved one instead of running MindGrab again
//                                 (for several runs over the same CTs, e.g. each fold; delete it if the CT changes)
//   --lead NAME                   fit a lead model: "Medtronic 3389 / 3387", "Medtronic SenSight",
//                                 "Boston Scientific Vercise", "Abbott Infinity", or a diameter in mm
//   --device cpu|webgpu|cuda      where the U-Net runs: cpu works everywhere; webgpu uses the GPU like the app  [cpu]
//                                 (about 2x faster on a Mac), for MindGrab too; cuda needs a Linux NVIDIA GPU and
//                                 onnxruntime-node's CUDA build (npm install --onnxruntime-node-install=cuda12).
//                                 Everything runs in fp32.
//   --threads N                   CPU threads                                               [all cores]
//   --tag TEXT                    added to output names: <ct>_TEXT_segmentation.nii.gz
//   --pattern TEXT                which files in a folder are CTs: part of the name (postop_ct), or a
//                                 pattern with * and ? (*CT*.nii.gz); case doesn't matter     [*CT*]
//   --out DIR                     write outputs here instead of next to each CT (a folder's subfolders are kept)
//   --skip-existing               leave CTs that already have a mask (the lead model is still fitted)
//   --fast                        fast mode (a box around the leads; not identical to normal mode)
//   Post-processing (the app's Settings; the defaults are the recommended ones):
//   --threshold P                 mask probability threshold                                 [0.99999398]
//   --no-hole-fill                no hole fill
//   --no-gap-fill                 no single-slice gap fill
//   --gap-tolerance N             gap fill tolerance (in-plane pixels)                       [1]
//   --gap-min-hu HU               hole fill and gap fill only where the CT is at least this   [1500]
//   --no-gap-hu-check             gap fill without the HU check
//   --progress-lines              progress as "@progress FRACTION MESSAGE" lines on stdout (for programs such as
//                                 the Slicer extension)
//   --quiet                       only one line per CT
import { existsSync, mkdirSync, readdirSync, readFileSync, realpathSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { availableParallelism } from 'node:os'
import { basename, dirname, join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { gzipSync } from 'node:zlib'
import { parseArgs } from 'node:util'

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..')
// --help prints the comment block at the top of this file.
const HELP = (() => {
  const lines = readFileSync(fileURLToPath(import.meta.url), 'utf8').split('\n').slice(1)
  const end = lines.findIndex((l) => !l.startsWith('//'))
  return lines.slice(0, end).map((l) => l.slice(3)).join('\n')
})()
// How to run this script again with the same options, as shown after the questions.
// In the lab bundle this script is <bundle>/CommandLine/tools/leadseg.mjs and the launcher is <bundle>/CommandLine/leadseg.
const COMMAND = existsSync(join(ROOT, 'leadseg')) && existsSync(join(ROOT, '..', 'models')) ? './leadseg' : 'node tools/leadseg.mjs'
const { LEAD_MODELS } = await import('../src/pipeline/leadmodel.js')

/** A path typed or dragged into the terminal: quotes, "\ " escapes and a leading ~ handled. */
function cleanPath(text) {
  let p = text.trim()
  if ((p.startsWith("'") && p.endsWith("'")) || (p.startsWith('"') && p.endsWith('"'))) p = p.slice(1, -1)
  else p = p.replace(/\\(.)/g, '$1')
  if (p === '~' || p.startsWith('~/')) p = join(process.env.HOME || '', p.slice(1))
  return p
}
const shellQuote = (a) => (/^[\w./,:=@+-]+$/.test(a) ? a : `"${a.replace(/(["\\$`])/g, '\\$1')}"`)

/** No arguments in a terminal: ask for everything, show the equivalent one-line command, return its arguments. */
async function askQuestions() {
  const { createInterface } = await import('node:readline/promises')
  const rl = createInterface({ input: process.stdin, output: process.stdout })
  const q = async (text, def = '') => (await rl.question(def !== '' ? `${text} [${def}]: ` : `${text}: `)).trim() || def
  const yes = async (text, def) => {
    for (;;) {
      const a = (await q(`${text} (y/n)`, def ? 'y' : 'n')).toLowerCase()
      if (['y', 'yes'].includes(a)) return true
      if (['n', 'no'].includes(a)) return false
    }
  }
  console.log('LeadSeg: DBS lead segmentation. Answer each question; Enter keeps the answer in [brackets].')
  console.log(`(Next time you can skip the questions: ${COMMAND} --help shows the one-line form.)\n`)
  let input
  for (;;) {
    input = cleanPath(await q('Path to a CT (.nii or .nii.gz) or a folder of CTs (you can drag it into this window)'))
    if (input && existsSync(input)) break
    console.log(input ? `  Not found: ${input}` : '  Please give a path.')
  }
  const args = [input]
  const isFolder = statSync(input).isDirectory()
  console.log(['Recommended settings: remove the skull with MindGrab, model 1, hole fill and gap fill on, run on the CPU,',
    `  no lead model, results next to each CT${isFolder ? ', every *CT* file in the folder' : ''}.`].join('\n'))
  if (await yes('Use the recommended settings?', true)) {
    console.log(`\nThe same run as one line:\n  ${COMMAND} ${args.map(shellQuote).join(' ')}\n`)
    const go = await yes('Start now?', true)
    rl.close()
    if (!go) process.exit(0)
    return args
  }
  if (isFolder) {
    const pattern = await q('  Which files in the folder are CTs? (part of the file name, e.g. postop_ct)', '*CT*')
    if (pattern !== '*CT*') args.push('--pattern', pattern)
  }
  if (!(await yes('Remove the skull first (MindGrab)? Answer n only if the CT is already deskulled', true))) args.push('--no-deskull')
  else if (await yes('  Also save the deskulled CT?', false)) args.push('--save-deskulled')
  for (;;) {
    const m = await q('Model: 1 = one model, 5 = all five (ensemble, about 5x slower)', '1')
    if (m === '1') break
    if (m === '5') {
      args.push('--folds', '1,2,3,4,5')
      break
    }
  }
  const names = Object.keys(LEAD_MODELS)
  console.log('Lead model (a tube of the real lead diameter):')
  console.log(['  0 = none', ...names.map((n, i) => `  ${i + 1} = ${n} (${LEAD_MODELS[n].toFixed(2)} mm)`), '  or type a diameter in mm, e.g. 1.4'].join('\n'))
  for (;;) {
    const l = await q('Lead model', '0')
    const i = Number(l)
    if (l === '0') break
    if (Number.isInteger(i) && i >= 1 && i <= names.length) {
      args.push('--lead', names[i - 1])
      break
    }
    if (i >= 0.5 && i <= 3) {
      args.push('--lead', l)
      break
    }
    console.log('  Type 0, a number from the list, or a diameter between 0.5 and 3 mm.')
  }
  const mac = process.platform === 'darwin'
  for (;;) {
    const d = (await q('Run the model on: cpu, webgpu (the GPU), or cuda (NVIDIA GPU on Linux)', mac ? 'webgpu' : 'cpu')).toLowerCase()
    if (['cpu', 'webgpu', 'cuda'].includes(d)) {
      if (d !== 'cpu') args.push('--device', d)
      break
    }
  }
  const out = cleanPath(await q(`Where to save the results? Enter = next to each CT, or type a folder`, ''))
  if (out) args.push('--out', out)
  if (isFolder && (await yes('Leave out CTs that already have a segmentation?', true))) args.push('--skip-existing')
  console.log(`\nThe same run as one line:\n  ${COMMAND} ${args.map(shellQuote).join(' ')}\n`)
  const go = await yes('Start now?', true)
  rl.close()
  if (!go) process.exit(0)
  return args
}

/** onnxruntime-node and MindGrab are installed with npm install; offer to do that when asking questions. */
async function loadRuntime(interactive) {
  try {
    return await import('onnxruntime-node')
  } catch (e) {
    if (e?.code !== 'ERR_MODULE_NOT_FOUND') throw e
  }
  const how = `cd "${ROOT}" && npm install`
  if (!interactive) {
    console.error(`leadseg: the command-line parts are not installed yet. Run once (needs internet, ~300 MB):\n  ${how}`)
    process.exit(2)
  }
  const { createInterface } = await import('node:readline/promises')
  const rl = createInterface({ input: process.stdin, output: process.stdout })
  const a = (await rl.question('The command-line parts are not installed yet. Install them now (needs internet, ~300 MB)? (y/n) [y]: ')).trim().toLowerCase()
  rl.close()
  if (a && !['y', 'yes'].includes(a)) process.exit(0)
  const { spawnSync } = await import('node:child_process')
  const r = spawnSync('npm', ['install', '--no-audit', '--no-fund'], { cwd: ROOT, stdio: 'inherit', shell: process.platform === 'win32' })
  if (r.status !== 0) {
    console.error(`leadseg: npm install failed. Is Node.js installed (https://nodejs.org)? Try:\n  ${how}`)
    process.exit(2)
  }
  return import('onnxruntime-node')
}

let argv = process.argv.slice(2)
const interactive = argv.length === 0 && process.stdin.isTTY && process.stdout.isTTY
if (argv.length === 0 && !interactive) {
  console.log(HELP)
  process.exit(1)
}
if (interactive) {
  await loadRuntime(true) // before the questions, so a missing install is found first
  argv = await askQuestions()
}

const { values: opt, positionals: inputs } = parseArgs({
  args: argv,
  allowPositionals: true,
  options: {
    folds: { type: 'string', default: '1' },
    'no-deskull': { type: 'boolean', default: false },
    'save-deskulled': { type: 'boolean', default: false },
    'reuse-deskulled': { type: 'boolean', default: false },
    mindgrab: { type: 'string', default: process.env.LEADSEG_MINDGRAB || 'auto' },
    lead: { type: 'string' },
    device: { type: 'string', default: 'cpu' },
    threads: { type: 'string' },
    tag: { type: 'string', default: '' },
    pattern: { type: 'string' },
    out: { type: 'string' },
    'skip-existing': { type: 'boolean', default: false },
    fast: { type: 'boolean', default: false },
    quiet: { type: 'boolean', default: false },
    threshold: { type: 'string' },
    'no-hole-fill': { type: 'boolean', default: false },
    'no-gap-fill': { type: 'boolean', default: false },
    'gap-tolerance': { type: 'string' },
    'gap-min-hu': { type: 'string' },
    'no-gap-hu-check': { type: 'boolean', default: false },
    'progress-lines': { type: 'boolean', default: false },
    help: { type: 'boolean', short: 'h', default: false },
  },
})
if (opt.help || !inputs.length) {
  console.log(HELP)
  process.exit(opt.help ? 0 : 1)
}

// MindGrab's CPU build needs a cross-origin-isolated page in a browser; Node has no such restriction.
globalThis.crossOriginIsolated = true
// fp32 only: on NVIDIA GPUs cuDNN/cuBLAS would otherwise use TF32 (lower precision). Set before CUDA loads.
if (opt.device === 'cuda') process.env.NVIDIA_TF32_OVERRIDE = '0'
const ort = await loadRuntime(false)
const { Engine } = await import('../src/engine/core.js')
const { DEFAULT_SETTINGS } = await import('../src/pipeline/constants.js')
const { batchMaskName, leadModelNameForMask, sanitizeOutputTag, selectBatchFiles, stripImageExtension, DEFAULT_BATCH_PATTERN } = await import('../src/batch/names.js')

const fail = (msg) => {
  console.error(`leadseg: ${msg}`)
  process.exit(2)
}

// ---------------------------------------------------------------- options
const folds = opt.folds.split(',').map(Number)
if (!folds.length || folds.some((f) => !Number.isInteger(f) || f < 1 || f > 5)) fail(`--folds must be 1–5 or a list such as 1,2,3,4,5 (got "${opt.folds}")`)
let lead = null
if (opt.lead) {
  if (LEAD_MODELS[opt.lead]) lead = { type: opt.lead, diameter: LEAD_MODELS[opt.lead] }
  else if (Number(opt.lead) >= 0.5 && Number(opt.lead) <= 3) lead = { type: 'Custom', diameter: Number(opt.lead) }
  else fail(`--lead must be one of ${Object.keys(LEAD_MODELS).map((k) => `"${k}"`).join(', ')}, or a diameter of 0.5–3 mm`)
}
// CoreML is left out on purpose: it computes in half precision, which changes the mask. Everything runs in fp32.
const DEVICES = { cpu: 'cpu', webgpu: 'webgpu', cuda: 'cuda' }
if (!DEVICES[opt.device]) fail(`--device must be one of ${Object.keys(DEVICES).join(', ')}`)
const MINDGRAB_BIN = opt['no-deskull'] ? null : nativeMindgrabPath()
const settings = { cropToLeads: opt.fast, backend: opt.device }
const num = (name, lo, hi, int = false) => {
  const v = Number(opt[name])
  if (!(v >= lo && v <= hi) || (int && !Number.isInteger(v))) fail(`--${name} must be ${int ? 'a whole number' : 'a number'} from ${lo} to ${hi} (got "${opt[name]}")`)
  return v
}
const threads = opt.threads !== undefined ? num('threads', 1, 1024, true) : availableParallelism()
if (opt.threshold !== undefined) settings.threshold = num('threshold', 0, 1)
if (opt['no-hole-fill']) settings.holeFill = false
if (opt['no-gap-fill']) settings.gapFill = false
if (opt['gap-tolerance'] !== undefined) settings.gapFillTolerance = num('gap-tolerance', 0, 20, true)
if (opt['gap-min-hu'] !== undefined) settings.gapFillMinHu = num('gap-min-hu', -1024, 4000)
if (opt['no-gap-hu-check']) settings.gapFillHuCheck = false

// models/ of the repo, or of the lab bundle (this script is then in <bundle>/CommandLine/tools/).
const MODELS = [join(ROOT, 'models'), join(ROOT, '..', 'models')].find((d) => existsSync(join(d, 'manifest.json')))
if (!MODELS) fail('models/manifest.json is missing: run node tools/fetch_models.mjs first')
const manifestPath = join(MODELS, 'manifest.json')
const manifest = JSON.parse(readFileSync(manifestPath, 'utf8'))
for (const f of folds) {
  if (!existsSync(join(MODELS, `fold${f}.fp32.onnx`))) fail(`models/fold${f}.fp32.onnx is missing${manifest.models[`fold${f}.fp32.onnx`] ? ' (download the models: node tools/fetch_models.mjs)' : ' (this bundle has only some folds)'}`)
}

// ---------------------------------------------------------------- inputs
/** Every file under dir, as paths relative to it with "/" separators. */
function walk(dir, prefix = '', seen = new Set([realpathSync(dir)])) {
  const out = []
  for (const e of readdirSync(dir, { withFileTypes: true })) {
    const rel = prefix + e.name
    const isDir = e.isDirectory() || (e.isSymbolicLink() && statSync(join(dir, e.name), { throwIfNoEntry: false })?.isDirectory())
    if (isDir) {
      const real = realpathSync(join(dir, e.name)) // symlinked folders are followed too, each folder once (no loops)
      if (seen.has(real)) continue
      seen.add(real)
      out.push(...walk(join(dir, e.name), rel + '/', seen))
    } else out.push(rel)
  }
  return out
}
/** A saved deskulled CT is not a CT of its own while the CT it came from is there too (as in the app's batch). */
const isDeskulledCopy = (path) => {
  const base = stripImageExtension(path)
  return base?.endsWith('_deskulled') && ['.nii.gz', '.nii'].some((ext) => existsSync(base.slice(0, -'_deskulled'.length) + ext))
}
// Each CT and the folder its outputs go to: next to the CT, or under --out keeping the CT's subfolder (relative to
// the folder given), so subjects whose CTs share a file name (sub-01/postop_ct.nii, sub-02/postop_ct.nii) never collide.
// A pattern without * or ? means "the file name contains it": postop_ct → *postop_ct*.
const pattern = ((p) => (/[*?[]/.test(p) ? p : `*${p}*`))((opt.pattern ?? DEFAULT_BATCH_PATTERN).trim() || DEFAULT_BATCH_PATTERN)
const cts = []
const isNifti = (f) => /\.nii(\.gz)?$/i.test(f)
for (const input of inputs) {
  const p = resolve(input)
  if (!existsSync(p)) fail(`not found: ${input}`)
  if (statSync(p).isDirectory()) {
    const rels = selectBatchFiles(walk(p), pattern).filter((rel) => !isDeskulledCopy(join(p, rel)))
    const nrrd = rels.filter((rel) => !isNifti(rel))
    if (nrrd.length) console.error(`leadseg: skipping ${nrrd.length} NRRD file(s) in ${input} (convert them to NIfTI): ${nrrd.join(', ')}`)
    const found = rels.filter(isNifti)
    if (!found.length) console.error(`leadseg: no NIfTI CTs matching "${pattern}" in ${input}`)
    for (const rel of found) cts.push({ path: join(p, rel), out: opt.out ? join(resolve(opt.out), dirname(rel)) : dirname(join(p, rel)) })
  } else {
    if (!isNifti(p)) fail(`not a NIfTI file (.nii or .nii.gz): ${input}`)
    cts.push({ path: p, out: opt.out ? resolve(opt.out) : dirname(p) })
  }
}
if (!cts.length) fail('nothing to segment')
const maskPathOf = (ct) => join(ct.out, batchMaskName(basename(ct.path), opt.tag))
const seen = new Map()
for (const ct of cts) {
  const m = maskPathOf(ct)
  if (seen.has(m)) fail(`${seen.get(m)} and ${ct.path} would both be saved as ${m}; give them separately with different --out folders or --tag`)
  seen.set(m, ct.path)
}

// ---------------------------------------------------------------- engine
/** The native MindGrab program to use (--mindgrab), or null for the built-in one. */
function nativeMindgrabPath() {
  if (opt.mindgrab === 'builtin') return null
  if (opt.mindgrab !== 'auto') {
    if (!existsSync(opt.mindgrab)) fail(`--mindgrab: not found: ${opt.mindgrab}`)
    return opt.mindgrab
  }
  // The lab bundle ships it in <bundle>/mindgrab/<platform>-<arch>/ (this script is <bundle>/CommandLine/tools/leadseg.mjs).
  const exe = process.platform === 'win32' ? 'brainchop-mindgrab.exe' : 'brainchop-mindgrab'
  const dir = `${process.platform}-${process.arch}`
  return [join(ROOT, '..', 'mindgrab', dir, exe), join(ROOT, 'mindgrab', dir, exe)].find((p) => existsSync(p)) ?? null
}

/**
 * Brainchop's native MindGrab as the engine's MindGrab. Its backend follows --device: cuda → the NVIDIA GPU (fp16,
 * --no-turbo), webgpu → the GPU (Metal on a Mac; fp16), cpu → the CPU (exact fp32). It is copied to a temporary folder
 * first, as network shares may drop the executable bit. If it fails, the engine falls back to the built-in MindGrab.
 */
function nativeMindgrab(bin) {
  if (!bin) return null
  const backend = opt.device === 'cuda' ? 'cuda' : opt.device === 'webgpu' ? (process.platform === 'darwin' ? 'metal' : 'auto') : 'cpu'
  const label = `native ${backend} ${backend === 'cpu' ? 'fp32' : 'fp16'}`
  let local = null
  const prepare = async () => {
    const { mkdtempSync, copyFileSync, chmodSync } = await import('node:fs')
    const { tmpdir } = await import('node:os')
    const { spawnSync } = await import('node:child_process')
    local = join(mkdtempSync(join(tmpdir(), 'leadseg-mindgrab-')), basename(bin))
    copyFileSync(bin, local)
    chmodSync(local, 0o755)
    if (process.platform === 'darwin') spawnSync('xattr', ['-d', 'com.apple.quarantine', local]) // downloaded zip
    process.on('exit', () => { try { rmSync(dirname(local), { recursive: true, force: true }) } catch {} })
  }
  return async (ct) => {
    if (!local) await prepare()
    const { mkdtempSync } = await import('node:fs')
    const { tmpdir } = await import('node:os')
    const { spawnSync } = await import('node:child_process')
    const dir = mkdtempSync(join(tmpdir(), 'leadseg-deskull-'))
    try {
      const input = join(dir, ct[0] === 0x1f && ct[1] === 0x8b ? 'ct.nii.gz' : 'ct.nii')
      writeFileSync(input, ct)
      const args = [input, '--ct', '--no-turbo', '-backend', backend, '--mask', join(dir, 'mask.nii'), '-o', join(dir, 'out.nii')]
      if (backend === 'cpu') args.push('-cpu', String(threads))
      const r = spawnSync(local, args, { encoding: 'utf8' })
      if (r.error || r.status !== 0) throw new Error((r.error?.message || r.stderr || r.stdout || `exit ${r.status}`).trim().split('\n').slice(-2).join(' '))
      return { mask: readFileSync(join(dir, 'mask.nii')), backend: label }
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  }
}

/** With --device webgpu: give Node a WebGPU (Google's Dawn, the webgpu package) for MindGrab. Null otherwise. */
async function mindgrabGpu() {
  if (opt.device !== 'webgpu') return null
  const { create, globals } = await import('webgpu')
  Object.assign(globalThis, globals)
  const gpu = create([])
  // A software adapter (e.g. Mesa llvmpipe, when the NVIDIA Vulkan driver isn't installed) runs on the CPU.
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' })
  const info = adapter?.info ?? {}
  const what = [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(' ')
  if (!adapter || adapter.isFallbackAdapter || /llvmpipe|lavapipe|swiftshader|software/i.test(what)) {
    fail(`--device webgpu found no real GPU here (${what || 'no adapter'}): this machine's GPU driver has no Vulkan support. Use --device cuda or cpu.`)
  }
  if (!globalThis.navigator) globalThis.navigator = {}
  Object.defineProperty(globalThis.navigator, 'gpu', { value: gpu, configurable: true })
  // MindGrab loads its weights with fetch(file://…), which Node's fetch can't do.
  const realFetch = globalThis.fetch
  globalThis.fetch = async (input, init) => {
    const url = String(input?.url ?? input)
    return url.startsWith('file:') ? new Response(readFileSync(fileURLToPath(url))) : realFetch(input, init)
  }
  return gpu
}

ort.env.logLevel = 'error'
const providers = { cpu: ['cpu'], webgpu: ['webgpu'], cuda: ['cuda'] }
let lastLine = ''
const engine = new Engine({
  ort,
  manifest,
  createSession: (bytes, backend) => ort.InferenceSession.create(new Uint8Array(bytes), {
    executionProviders: providers[backend],
    graphOptimizationLevel: 'all',
    intraOpNumThreads: threads,
    logSeverityLevel: 3,
  }),
  loadModelBytes: async (file, entry) => {
    const bytes = readFileSync(join(MODELS, file))
    if (createHash('sha256').update(bytes).digest('hex') !== entry.sha256) throw new Error(`models/${file} does not match models/manifest.json; re-export it`)
    return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length)
  },
  chooseBackend: ({ backend }) => ({ backend, label: backend === 'cpu' ? `CPU (onnxruntime-node, ${threads} threads)` : `${backend} (onnxruntime-node)` }),
  gpu: await mindgrabGpu(), // with --device webgpu the built-in MindGrab runs on the GPU too, else on the CPU
  mindgrab: nativeMindgrab(MINDGRAB_BIN),
  progress: opt['progress-lines'] ? (stage, p, message) => {
    const line = `@progress ${p.toFixed(3)} ${message}`
    if (line !== lastLine) console.log(line)
    lastLine = line
  } : opt.quiet || !process.stderr.isTTY ? null : (stage, p, message) => {
    const line = `  ${message} ${Math.round(100 * p)}%`
    if (line !== lastLine) process.stderr.write(`\r${line.padEnd(lastLine.length)}`)
    lastLine = line
  },
  log: opt.quiet ? null : (message) => {
    if (opt['progress-lines']) return console.log(`  ${message}`)
    if (lastLine) process.stderr.write(`\r${' '.repeat(lastLine.length)}\r`)
    lastLine = ''
    console.log(`  ${message}`)
  },
})

// ---------------------------------------------------------------- run
/** A path as typed would be clearest: relative if it is inside the current folder, else the full path. */
const show = (p) => {
  const rel = relative(process.cwd(), p)
  return rel && !rel.startsWith('..') ? rel : p
}
if (!opt.quiet) {
  const s = { ...DEFAULT_SETTINGS, ...settings }
  console.log(`LeadSeg: ${cts.length} CT(s); folds ${folds.join(',')}; ${opt['no-deskull'] ? 'no deskull' : MINDGRAB_BIN ? 'MindGrab deskull (native)' : 'MindGrab deskull (built-in)'}; device ${opt.device}; ` +
    `threshold ${s.threshold}; hole fill ${s.holeFill ? `on (> ${s.holeFillLow} or ≥ ${s.gapFillMinHu} HU)` : 'off'}; ` +
    `gap fill ${s.gapFill ? `on (${s.gapFillTolerance} px)` : 'off'}; ${lead ? `lead model ${lead.type} ${lead.diameter.toFixed(2)} mm` : 'no lead model'}; fp32`)
}
const rows = []
const counts = { segmented: 0, skipped: 0, failed: 0 }
const t0 = performance.now()
for (const [i, { path: ct, out }] of cts.entries()) {
  const name = basename(ct)
  const shown = show(ct) || name
  const row = { ct: shown, status: '', deskulled: false, mask_voxels: '', mask_cm3: '', lead_model: lead?.type ?? '', lead_diameter_mm: lead?.diameter.toFixed(2) ?? '', leads: '', seconds: '', error: '' }
  const ts = performance.now()
  if (!opt.quiet) console.log(`[${i + 1}/${cts.length}] ${shown}`)
  const maskName = batchMaskName(name, opt.tag)
  const maskPath = join(out, maskName)
  try {
    mkdirSync(out, { recursive: true }) // inside the try: an unwritable folder fails this CT, not the whole run
    const file = readFileSync(ct)
    let input = file
    const deskulledPath = join(out, `${stripImageExtension(name)}_deskulled.nii.gz`)
    const reuse = opt['reuse-deskulled'] && !opt['no-deskull'] && existsSync(deskulledPath)
    if (opt['skip-existing'] && existsSync(maskPath)) {
      row.status = 'skipped'
      counts.skipped++
      if (lead) await engine.setLast(reuse ? readFileSync(deskulledPath) : file, readFileSync(maskPath), name)
    } else {
      if (reuse) {
        input = readFileSync(deskulledPath)
        row.deskulled = true
        if (!opt.quiet) console.log(`  Deskull: reusing ${show(deskulledPath)}`)
      } else if (!opt['no-deskull']) {
        input = (await engine.deskull(file)).ct
        row.deskulled = true
        if (opt['save-deskulled'] || opt['reuse-deskulled']) {
          if (existsSync(deskulledPath)) console.error(`  ${deskulledPath} already exists; not overwritten.`)
          else writeFileSync(deskulledPath, gzipSync(input))
        }
      }
      const r = await engine.segment(input, name, folds, settings)
      writeFileSync(maskPath, r.maskNifti)
      row.status = 'done'
      row.mask_voxels = r.stats.mask_voxels
      row.mask_cm3 = (r.stats.mask_mm3 / 1000).toFixed(3)
      counts.segmented++
    }
    if (lead) {
      const l = await engine.leadModel(lead.type, lead.diameter)
      writeFileSync(join(out, leadModelNameForMask(maskName)), l.leadNifti)
      row.leads = l.leads.length
    }
  } catch (e) {
    row.status = 'failed'
    row.error = String(e?.message || e)
    counts.failed++
  }
  row.seconds = ((performance.now() - ts) / 1000).toFixed(1)
  rows.push(row)
  const what = row.status === 'failed' ? `FAILED: ${row.error}` : row.status === 'skipped' ? 'skipped (mask exists)'
    : `${row.mask_cm3} cm³${row.leads !== '' ? `, ${row.leads} lead(s)` : ''} → ${show(maskPath)}`
  console.log(`${opt.quiet ? `[${i + 1}/${cts.length}] ${shown}: ` : '  '}${what} (${row.seconds}s)`)
}

const q = (v) => `"${String(v ?? '').replace(/"/g, '""')}"`
const header = Object.keys(rows[0])
const csv = [header.join(','), ...rows.map((r) => header.map((k) => (['ct', 'lead_model', 'error'].includes(k) ? q(r[k]) : k === 'deskulled' ? (r[k] ? 'yes' : 'no') : r[k])).join(','))].join('\n') + '\n'
const tag = sanitizeOutputTag(opt.tag)
const csvName = `leadseg${tag ? `_${tag}` : ''}_summary.csv`
// The summary goes to --out (or the current folder); if that can't be written, to the current folder, else on screen.
let csvPath = null
for (const dir of [...new Set([opt.out ? resolve(opt.out) : process.cwd(), process.cwd()])]) {
  try {
    mkdirSync(dir, { recursive: true })
    writeFileSync(join(dir, csvName), csv)
    csvPath = join(dir, csvName)
    break
  } catch {}
}
console.log(`\n${counts.segmented} segmented, ${counts.skipped} skipped, ${counts.failed} failed in ${((performance.now() - t0) / 1000).toFixed(0)}s. ` +
  (csvPath ? `Summary: ${show(csvPath)}` : `Summary (could not be saved):\n${csv}`))
if (interactive) {
  const { createInterface } = await import('node:readline/promises')
  const rl = createInterface({ input: process.stdin, output: process.stdout })
  await rl.question('\nPress Enter to close.')
  rl.close()
}
process.exit(counts.failed ? 1 : 0)
