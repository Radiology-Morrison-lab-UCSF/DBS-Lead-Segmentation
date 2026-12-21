// Build the self-contained LeadSeg release bundle: no Python, PyTorch or model export on the user's side.
//
//   npm run release                 # all 5 folds (~650 MB zip)
//   npm run release -- --folds 1    # fold 1 only (~160 MB zip; the ensemble option is greyed out)
//   npm run release -- --no-zip     # just the folder
//   npm run release -- --slicer PATH  # another copy of the Slicer module (default: slicer/ in this repo)
//
// Output: release/LeadSeg-<version>-<yyyymmdd>[-fold1]/ and the matching .zip, with the three tools side by side,
// sharing one copy of the models and of native MindGrab (see tools/release/bundle/README.txt):
//   WebGUI/        the app: double-click "Start LeadSeg.command" (macOS) or "Start LeadSeg.bat" (Windows)
//   CommandLine/   leadseg / leadseg.cmd
//   Slicer/        the 3D Slicer module
//   models/  mindgrab/  licenses/  README.txt  VERSION.txt
// The bundle contains the model weights (Apache 2.0, like the code).
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { chmodSync, cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'

const ROOT = resolve(import.meta.dirname, '../..')
const args = process.argv.slice(2)
const foldsArg = args.includes('--folds') ? args[args.indexOf('--folds') + 1] : '1,2,3,4,5'
const folds = foldsArg.split(',').map(Number)
const pkg = JSON.parse(readFileSync(join(ROOT, 'package.json'), 'utf8'))
const date = new Date().toISOString().slice(0, 10).replaceAll('-', '')
const name = `LeadSeg-${pkg.version}-${date}${folds.length < 5 ? `-fold${folds.join('')}` : ''}`
const OUT = join(ROOT, 'release', name)
const mb = (n) => `${(n / 2 ** 20).toFixed(0)} MB`
// The git commit of a folder, or 'unknown' (e.g. a repo downloaded as a ZIP from GitHub has no .git).
const gitVersion = (cwd) => {
  try {
    const run = (a) => execFileSync('git', a, { cwd, stdio: ['ignore', 'pipe', 'ignore'] }).toString().trim()
    return run(['rev-parse', '--short', 'HEAD']) + (run(['status', '--porcelain']) ? ' (with uncommitted changes)' : '')
  } catch { return 'unknown' }
}
const du = (p) => (statSync(p).isDirectory() ? readdirSync(p).reduce((s, f) => s + du(join(p, f)), 0) : statSync(p).size)

/** Licence texts of every package the web app bundles (the production dependencies of the packages src/ imports),
 * for licenses/THIRD_PARTY_NOTICES-WebGUI.txt. */
function webNotices() {
  const roots = ['@niivue/niivue', 'onnxruntime-web', '@brainchop/core']
  const seen = new Map()
  const find = (name, from) => {
    for (let dir = from; ; dir = dirname(dir)) { // Node's lookup: nearest node_modules first
      const p = join(dir, 'node_modules', name)
      if (existsSync(join(p, 'package.json'))) return p
      if (dir === ROOT || dirname(dir) === dir) return null
    }
  }
  const visit = (name, from) => {
    const dir = find(name, from)
    if (!dir || seen.has(dir)) return
    const p = JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8'))
    seen.set(dir, p)
    for (const d of Object.keys(p.dependencies || {})) visit(d, dir)
  }
  for (const r of roots) visit(r, ROOT)
  const parts = [...seen].sort(([, a], [, b]) => a.name.localeCompare(b.name)).map(([dir, p]) => {
    const files = readdirSync(dir).filter((f) => /^(licen[cs]e|copying|notice)/i.test(f)).sort()
    const texts = files.map((f) => readFileSync(join(dir, f), 'utf8').trim())
    const lic = typeof p.license === 'string' ? p.license : p.license?.type ?? 'see text'
    return `${'='.repeat(78)}\n${p.name} ${p.version} (${lic})\n${'='.repeat(78)}\n` +
      (texts.length ? texts.join('\n\n') : p.name.startsWith('onnxruntime-') ? 'See onnxruntime-LICENSE and onnxruntime-ThirdPartyNotices.txt in this folder.'
      : `No licence file in the package; its package.json declares: ${lic}.`)
  })
  return 'Third-party software bundled into the LeadSeg web app (WebGUI/), with its licence texts.\n\n' + parts.join('\n\n') + '\n'
}

// 1. Models must exist (tools/python/export_onnx.py).
const manifest = JSON.parse(readFileSync(join(ROOT, 'models/manifest.json'), 'utf8'))
for (const f of folds) {
  const file = `fold${f}.fp32.onnx`
  if (!manifest.models[file] || !existsSync(join(ROOT, 'models', file))) {
    console.error(`Missing models/${file}: run tools/.venv/bin/python tools/python/export_onnx.py first.`)
    process.exit(1)
  }
}

// 2. Production build.
console.log('Building…')
execFileSync('npx', ['vite', 'build'], { cwd: ROOT, stdio: ['ignore', 'ignore', 'inherit'] })
const DIST = join(ROOT, 'dist')

// 3. Assemble: the app in WebGUI/ with only the ONNX Runtime files it loads; only the chosen fp32 models, in models/
// (shared: WebGUI's server maps /models/ to it).
rmSync(OUT, { recursive: true, force: true })
const WEB = join(OUT, 'WebGUI')
mkdirSync(WEB, { recursive: true })
for (const entry of readdirSync(DIST)) {
  if (entry === 'models' || entry === 'ort' || entry === 'serve.mjs') continue
  cpSync(join(DIST, entry), join(WEB, entry), { recursive: true })
}
// The worker loads ORT from /ort/ (backend.js sets wasmPaths), so Vite's own copy of the .wasm is unused.
for (const f of readdirSync(join(WEB, 'assets'))) if (/^ort-.*\.wasm$/.test(f)) rmSync(join(WEB, 'assets', f))
mkdirSync(join(WEB, 'ort'))
for (const f of ['ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.asyncify.wasm']) {
  cpSync(join(ROOT, 'node_modules/onnxruntime-web/dist', f), join(WEB, 'ort', f))
}
mkdirSync(join(OUT, 'models'))
const models = {}
for (const f of folds) {
  const file = `fold${f}.fp32.onnx`
  cpSync(join(ROOT, 'models', file), join(OUT, 'models', file))
  models[file] = manifest.models[file]
}
writeFileSync(join(OUT, 'models/manifest.json'), JSON.stringify({ ...manifest, models }, null, 2) + '\n')

rmSync(DIST, { recursive: true, force: true }) // everything needed is now in OUT

// 3b. The command line (tools/leadseg.mjs) in CommandLine/, with the pipeline code it shares with the app and its
// launchers leadseg / leadseg.cmd. It uses the shared models/ and mindgrab/; its dependencies are installed on first
// use with `npm install` in CommandLine/ (onnxruntime-node alone is ~300 MB for all platforms, so it isn't shipped).
const CLI = join(OUT, 'CommandLine')
cpSync(join(ROOT, 'tools/leadseg.mjs'), join(CLI, 'tools/leadseg.mjs'))
cpSync(join(ROOT, 'src/engine/core.js'), join(CLI, 'src/engine/core.js'))
cpSync(join(ROOT, 'src/batch/names.js'), join(CLI, 'src/batch/names.js'))
for (const f of readdirSync(join(ROOT, 'src/pipeline'))) if (f.endsWith('.js')) cpSync(join(ROOT, 'src/pipeline', f), join(CLI, 'src/pipeline', f))
const deps = Object.fromEntries(['@brainchop/core', 'onnxruntime-node', 'webgpu'].map((d) => [d, pkg.dependencies[d]]))
writeFileSync(join(CLI, 'package.json'), JSON.stringify({
  name: 'leadseg', version: pkg.version, private: true, type: 'module',
  description: 'LeadSeg on the command line: same pipeline as the app.', license: 'Apache-2.0',
  bin: { leadseg: 'tools/leadseg.mjs' }, scripts: { leadseg: 'node tools/leadseg.mjs' }, engines: { node: '>=20' }, dependencies: deps,
  // npm 11+ runs dependency install scripts only when allowed here: onnxruntime-node's fetches the CUDA add-on on
  // Linux x64 (--device cuda), webgpu's clears macOS quarantine on its GPU library.
  allowScripts: pkg.allowScripts,
}, null, 2) + '\n')
writeFileSync(join(CLI, 'leadseg'), '#!/bin/sh\n# LeadSeg on the command line. ./leadseg asks questions; ./leadseg CT_OR_FOLDER [options] runs at once; ./leadseg --help\n' +
  'exec node "$(dirname "$0")/tools/leadseg.mjs" "$@"\n')
writeFileSync(join(CLI, 'leadseg.cmd'), '@echo off\r\nrem LeadSeg on the command line. leadseg asks questions; leadseg CT_OR_FOLDER [options] runs at once; leadseg --help\r\n' +
  'node "%~dp0tools\\leadseg.mjs" %*\r\nif "%~1"=="" pause\r\n')
chmodSync(join(CLI, 'leadseg'), 0o755)

// 3c. Brainchop's native MindGrab (the same version as @brainchop/core, MIT; its licence is in licenses/), one program per
// system in mindgrab/<platform>-<arch>/. The command line uses it automatically: on an NVIDIA server it deskulls on the GPU
// (fp16, ~2 s) where the built-in MindGrab would need Vulkan. From the brainchop wheels on PyPI, cached in release/.cache.
const bcVersion = JSON.parse(readFileSync(join(ROOT, 'node_modules/@brainchop/core/package.json'), 'utf8')).version
const NATIVE = [
  ['linux-x64', 'manylinux_2_28_x86_64', 'brainchop-mindgrab'],
  ['darwin-arm64', 'macosx_14_0_arm64', 'brainchop-mindgrab'],
  ['win32-x64', 'win_amd64', 'brainchop-mindgrab.exe'],
]
// sha256 of each wheel, from PyPI (https://pypi.org/pypi/brainchop/<version>/json): a download that doesn't match is refused.
// When @brainchop/core is updated, add the new version's hashes here.
const WHEEL_SHA256 = {
  '1.1.7': {
    manylinux_2_28_x86_64: 'bfa7591b364950f0f4ce10e526e6f383811867e3383c0ed70e0663eaf0d1e212',
    macosx_14_0_arm64: '6da5de6e593517e125097e5b171a34e0fcaf7b44036974083ca439ded70d5867',
    win_amd64: 'e031e1908d91c8e03315b7d4bc2d39896e353853e07e7cc320d2f97f55ec9043',
  },
}
const cache = join(ROOT, 'release', '.cache', `brainchop-${bcVersion}`)
mkdirSync(cache, { recursive: true })
for (const [dir, platform, exe] of NATIVE) {
  const wheel = `brainchop-${bcVersion}-py3-none-${platform}.whl`
  try {
    if (!existsSync(join(cache, wheel))) {
      execFileSync('python3', ['-m', 'pip', 'download', `brainchop==${bcVersion}`, '--no-deps', '--platform', platform,
        '--only-binary=:all:', '-d', cache, '-q'], { stdio: ['ignore', 'ignore', 'inherit'] })
    }
    const want = WHEEL_SHA256[bcVersion]?.[platform]
    const got = createHash('sha256').update(readFileSync(join(cache, wheel))).digest('hex')
    if (got !== want) {
      rmSync(join(cache, wheel), { force: true })
      throw new Error(want ? `${wheel}: sha256 ${got} does not match the pinned ${want}` : `no pinned sha256 for ${wheel} (add it to WHEEL_SHA256)`)
    }
    mkdirSync(join(OUT, 'mindgrab', dir), { recursive: true })
    writeFileSync(join(OUT, 'mindgrab', dir, exe), execFileSync('unzip', ['-p', join(cache, wheel), `brainchop_cli/bin/${exe}`], { maxBuffer: 64 * 2 ** 20 }))
    chmodSync(join(OUT, 'mindgrab', dir, exe), 0o755)
  } catch (e) {
    console.warn(`Native MindGrab for ${dir} not included (${e.message.split('\n')[0]}); the built-in MindGrab is used there.`)
  }
}

chmodSync(join(CLI, 'tools/leadseg.mjs'), 0o755)

// 3d. The 3D Slicer module (slicer/ in this repo, or --slicer PATH) in Slicer/. In the bundle it
// segments through CommandLine/ (the same engine, ONNX models and MindGrab), so it ships without its PyTorch weights or
// MindGrab.
const slicerRepo = resolve(args.includes('--slicer') ? args[args.indexOf('--slicer') + 1] : join(ROOT, 'slicer'))
let slicerGit = ''
if (existsSync(join(slicerRepo, 'Scripts/DBSLeadSegment.py'))) {
  const SLICER = join(OUT, 'Slicer')
  cpSync(join(slicerRepo, 'Scripts/DBSLeadSegment.py'), join(SLICER, 'DBSLeadSegment.py'))
  for (const d of ['UI', 'Icons']) cpSync(join(slicerRepo, 'Scripts/Resources', d), join(SLICER, 'Resources', d), { recursive: true })
  if (args.includes('--slicer')) slicerGit = gitVersion(slicerRepo)  // otherwise it is part of this repo's commit
  console.log(`Slicer module from ${slicerRepo}`)
} else {
  console.warn(`No Slicer module: ${slicerRepo}/Scripts/DBSLeadSegment.py not found (use --slicer PATH); the bundle has no Slicer/ folder.`)
}

// 4. Launchers (in WebGUI/) and instructions (at the top).
const BUNDLE = join(ROOT, 'tools/release/bundle')
for (const f of readdirSync(BUNDLE)) cpSync(join(BUNDLE, f), join(f === 'README.txt' ? OUT : WEB, f))
mkdirSync(join(OUT, 'licenses'))
for (const f of ['LICENSE', 'THIRD_PARTY_NOTICES.md']) cpSync(join(ROOT, 'node_modules/@brainchop/core', f), join(OUT, 'licenses', `brainchop-${f}`))
cpSync(join(ROOT, 'node_modules/@niivue/niivue/LICENSE'), join(OUT, 'licenses', 'niivue-LICENSE'))  // BSD 2-Clause: bundled in WebGUI/assets
cpSync(join(ROOT, 'LICENSE'), join(OUT, 'licenses', 'LICENSE')) // LeadSeg itself (code and model weights): Apache 2.0
// ONNX Runtime (MIT): its npm package has no LICENSE file, and its WASM build includes third-party code, so both its
// licence and its ThirdPartyNotices.txt (same version, from its GitHub repo) are kept in tools/release/licenses/.
for (const f of ['onnxruntime-LICENSE', 'onnxruntime-ThirdPartyNotices.txt']) cpSync(join(ROOT, 'tools/release/licenses', f), join(OUT, 'licenses', f))
if (existsSync(join(OUT, 'Slicer')) && existsSync(join(slicerRepo, 'LICENSE'))) cpSync(join(slicerRepo, 'LICENSE'), join(OUT, 'licenses', 'slicer-module-LICENSE'))
writeFileSync(join(OUT, 'licenses', 'THIRD_PARTY_NOTICES-WebGUI.txt'), webNotices())
chmodSync(join(WEB, 'Start LeadSeg.command'), 0o755)
chmodSync(join(WEB, 'serve.mjs'), 0o755)
chmodSync(join(WEB, 'serve.py'), 0o755)
writeFileSync(join(OUT, 'VERSION.txt'), `${name}\nbuilt ${new Date().toISOString()}\nfolds ${folds.join(', ')} (fp32)\n` +
  `git ${gitVersion(ROOT)}\n` +
  (slicerGit ? `slicer module git ${slicerGit}\n` : ''))
console.log(`Folder: release/${name} (${mb(du(OUT))})`)

// 5. Zip (keeps the launcher executable on macOS/Linux).
if (!args.includes('--no-zip')) {
  const zip = join(ROOT, 'release', `${name}.zip`)
  rmSync(zip, { force: true })
  execFileSync('zip', ['-r', '-q', '-X', `${name}.zip`, name], { cwd: join(ROOT, 'release') })
  console.log(`Zip:    release/${name}.zip (${mb(statSync(zip).size)})`)
}
