import { DRAG_MODE, NiiVue, SHOW_RENDER, SLICE_TYPE } from '@niivue/niivue'
import { shiny } from '@niivue/niivue/assets/matcaps'
import { CT_CLIP_MAX, CT_CLIP_MIN, DEFAULT_SETTINGS } from './pipeline/constants.js'
import { gzip } from './pipeline/nifti.js'
import { LEAD_MODELS, LEAD_MODEL_CUSTOM } from './pipeline/leadmodel.js'
import { initBatch } from './batch/panel.js'
import { leadModelNameForMask, stripImageExtension } from './batch/names.js'
import { sourceFromDrop } from './batch/source.js'
import { BRAIN_MESH_URL, leadFractions, leadPositions, makeLeadsMesh } from './demo/glassBrain.js'

const $ = (id) => document.getElementById(id)
const ui = {
  modelSelect: $('modelSelect'),
  runBtn: $('runBtn'),
  deskullBtn: $('deskullBtn'),
  leadSelect: $('leadSelect'),
  openBtn: $('openBtn'),
  saveBtn: $('saveBtn'),
  settingsBtn: $('settingsBtn'),
  fileInput: $('fileInput'),
  progress: $('progress'),
  location: $('location'),
  backend: $('backendStatus'),
  badge: $('resultBadge'),
  hint: $('footerHint'),
  empty: $('emptyState'),
  container: $('canvas-container'),
  dropHint: $('dropHint'),
  dialog: $('appDialog'),
}

// ---------------------------------------------------------------- state
const SETTINGS_KEY = 'dbs-lead-seg-settings-v3'
// Older saved settings, newest first, and the defaults that changed since each: those are reset when it is loaded.
const OLD_SETTINGS = [
  ['dbs-lead-seg-settings-v2', []], // saved when hysteresis (since removed) was on by default
  ['dbs-lead-seg-settings-v1', ['skipMetalFree']],
]
const state = {
  file: null, // File of the loaded CT
  original: null, // the CT with its skull, when `file` is a deskulled copy of it
  busy: false,
  caps: null,
  result: null, // last 'done' message from the worker
  lead: null, // last 'leadModelDone' message (true-size lead model), if any
  logs: [],
  settings: loadSettings(),
}
window.__dbs = state // handy for debugging and the e2e test
let batch = null // batch panel (initBatch below)

function loadSettings() {
  try {
    // The lead model always starts "off" and the custom diameter at 0.00 mm: both are chosen per session.
    let saved = JSON.parse(localStorage.getItem(SETTINGS_KEY))
    for (const [key, changed] of OLD_SETTINGS) {
      if (saved) break
      saved = JSON.parse(localStorage.getItem(key))
      for (const name of changed) if (saved) saved[name] = DEFAULT_SETTINGS[name]
    }
    // Settings that no longer exist (e.g. hysteresis, removed 2026-12-09) are dropped; new ones get their default.
    const known = Object.fromEntries(Object.entries(saved ?? {}).filter(([k]) => k in DEFAULT_SETTINGS))
    return { ...DEFAULT_SETTINGS, ...known, leadModel: '', leadDiameterCustom: 0 }
  } catch {
    return { ...DEFAULT_SETTINGS }
  }
}
function saveSettings() {
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(state.settings))
}
// URL flag, as on Brainchop: ?backend=webgpu|wasm
const params = new URLSearchParams(location.search)
if (params.get('backend')) state.settings.backend = params.get('backend')

// CT display range; kept while the page is open, so it carries over to the next CT.
const huRange = { min: CT_CLIP_MIN, max: CT_CLIP_MAX }

// ---------------------------------------------------------------- viewer
const nv = new NiiVue({
  // WebGPU renderer when available: with WebGL2, two overlays (mask + lead model) make every opacity change read
  // the blended overlay back from the GPU (~0.8 s); WebGPU does it on the GPU (~0.08 s). ?viewer=webgl2 forces WebGL2.
  backend: params.get('viewer') || (navigator.gpu ? 'webgpu' : 'webgl2'),
  matcaps: { Shiny: shiny },
  backgroundColor: [0, 0, 0, 1],
  is3DCrosshairVisible: true,
  isLegendVisible: false,
  isDragDropEnabled: false, // the page handles drops
  primaryDragMode: DRAG_MODE.crosshairPan, // click = crosshair, click-and-drag = pan (2D); drag rotates in 3D
  secondaryDragMode: DRAG_MODE.slicer3D,
  showRender: SHOW_RENDER.ALWAYS,
  crosshairGap: 11,
})
await nv.attachTo('gl1')
window.__nv = nv // debugging / benchmarks
nv.gamma = 1
nv.wheelZoomAnchor = 'pointer' // zoom towards the pointer, like maps and photo apps

// ---------------------------------------------------------------- trackpad pinch → zoom
// A trackpad pinch (and Ctrl + wheel) arrives as a wheel event with ctrlKey. NiiVue's own wheel handler zooms 2D
// views only in pan drag mode, one fixed step per event, which a pinch (dozens of tiny events) would make far too
// fast. So pinches are intercepted here, accumulated, and handed to NiiVue as one zoom step per PINCH_STEP pixels;
// over the 3D view the event goes through unchanged (NiiVue zooms it proportionally). Plain two-finger scrolling
// still changes the slice. preventDefault also stops the browser from zooming the whole page.
const PINCH_STEP = 6
let pinchAcc = 0
const canvasEl = $('gl1')
canvasEl.addEventListener('wheel', (e) => {
  if (!e.ctrlKey || e.__dbsZoomStep) return
  e.preventDefault()
  const rect = canvasEl.getBoundingClientRect()
  const dpr = window.devicePixelRatio || 1
  const hit = nv.view?.hitTest?.((e.clientX - rect.left) * dpr, (e.clientY - rect.top) * dpr)
  if (hit?.isRender) return // 3D view: NiiVue zooms proportionally to the pinch already
  e.stopImmediatePropagation()
  pinchAcc += e.deltaMode === WheelEvent.DOM_DELTA_LINE ? e.deltaY * 16 : e.deltaY
  while (Math.abs(pinchAcc) >= PINCH_STEP) {
    const sign = Math.sign(pinchAcc)
    pinchAcc -= sign * PINCH_STEP
    const mode = nv.secondaryDragMode
    nv.secondaryDragMode = DRAG_MODE.pan // in pan mode NiiVue's wheel zooms the 2D view, anchored at the pointer
    const step = new WheelEvent('wheel', { clientX: e.clientX, clientY: e.clientY, deltaY: sign * PINCH_STEP, bubbles: true, cancelable: true })
    step.__dbsZoomStep = true
    canvasEl.dispatchEvent(step)
    nv.secondaryDragMode = mode
  }
}, { capture: true, passive: false })
const initialView = { azimuth: nv.azimuth, elevation: nv.elevation, pan: [...nv.pan2Dxyzmm], scale: nv.scaleMultiplier }

// ---------------------------------------------------------------- home page: spinning glass brain
// A small, separate viewer inside the welcome card: the MNI152 brain as faint glass with two red DBS leads,
// slowly turning while the leads are implanted one after the other (make_implant_video.py style). Stopped once a
// CT is opened.
let demo = null
async function startDemo() {
  const canvas = $('brainCanvas')
  if (!canvas) return
  const nv2 = new NiiVue({
    backgroundColor: [0, 0, 0, 1],
    is3DCrosshairVisible: false,
    isDragDropEnabled: false,
    showRender: SHOW_RENDER.ALWAYS,
  })
  await nv2.attachTo('brainCanvas')
  nv2.sliceType = SLICE_TYPE.RENDER
  nv2.isOrientCubeVisible = false
  nv2.isOrientationTextVisible = false
  // Leads first so the translucent brain is drawn over them (and they show through it).
  await nv2.loadMeshes([
    { url: new File([makeLeadsMesh()], 'leads.mz3'), name: 'leads', color: [1, 0.18, 0.16, 1], opacity: 1 },
    { url: BRAIN_MESH_URL, name: 'MNI152 brain', color: [0xb8 / 255, 0xb6 / 255, 0xae / 255, 1], opacity: 0.2 },
  ])
  nv2.elevation = 20
  nv2.azimuth = 110
  nv2.scaleMultiplier = 1.0
  demo = { nv: nv2, raf: 0 }
  let last = performance.now()
  const t0 = last
  let lastFracs = ''
  const spin = (t) => {
    if (!demo) return
    nv2.azimuth = (nv2.azimuth + (t - last) * 0.015) % 360 // 15°/s, as in the video script
    last = t
    const fracs = leadFractions((t - t0) / 1000)
    const key = fracs.map((f) => f.toFixed(4)).join()
    if (key !== lastFracs) {
      nv2.updateMeshPositions(0, leadPositions(fracs)) // mesh 0 = the leads
      lastFracs = key
    }
    demo.raf = requestAnimationFrame(spin)
  }
  demo.raf = requestAnimationFrame(spin)
}

function stopDemo() {
  if (!demo) return
  cancelAnimationFrame(demo.raf)
  demo = null
}
startDemo().catch((e) => console.warn('glass brain failed', e))

// The right-drag brightness/contrast tool also changes the CT's range: show it in the HU boxes.
for (const type of ['pointerup', 'mouseup']) {
  window.addEventListener(type, () => setTimeout(() => {
    const ct = nv.volumes[0]
    if (!ct || state.busy || nv.secondaryDragMode !== DRAG_MODE.contrast) return
    Object.assign(huRange, { min: ct.calMin, max: ct.calMax })
    showHuRange()
  }, 100))
}

nv.addEventListener('locationChange', (e) => {
  if (state.busy) return
  const s = e.detail?.string || ''
  ui.location.textContent = s.split(/\s{3,}/).filter(Boolean).join(' · ')
})

// ---------------------------------------------------------------- worker
let worker = null
// One outstanding request per reply type: 'done' (run), 'leadModelDone', 'setLastDone'.
const pending = new Map()
const REPLY_FOR = { run: 'done', leadModel: 'leadModelDone', setLast: 'setLastDone', deskull: 'deskullDone' }
function callWorker(msg, transfer = []) {
  const reply = REPLY_FOR[msg.type]
  return new Promise((resolve, reject) => {
    pending.set(reply, { resolve, reject })
    worker.postMessage(msg, transfer)
  })
}
function settle(reply, value, error) {
  const p = pending.get(reply)
  pending.delete(reply)
  if (error) p?.reject(error)
  else p?.resolve(value)
}
const progressListeners = new Set()
function startWorker() {
  worker = new Worker(new URL('./engine/worker.js', import.meta.url), { type: 'module' })
  worker.onmessage = (ev) => onWorkerMessage(ev.data)
  worker.onerror = (ev) => {
    ev.preventDefault?.()
    onWorkerMessage({ type: 'error', message: ev.message || 'The segmentation worker crashed.' })
  }
  worker.postMessage({ type: 'probe' })
}
startWorker()

function onWorkerMessage(msg) {
  switch (msg.type) {
    case 'capabilities':
      state.caps = msg.caps
      showBackend()
      break
    case 'progress':
      setProgress(msg.progress)
      ui.location.textContent = msg.message || ''
      for (const fn of progressListeners) fn(msg.progress)
      break
    case 'log':
      state.logs.push(msg.message)
      console.info('[lead-seg]', msg.message)
      break
    case 'done':
    case 'leadModelDone':
    case 'setLastDone':
    case 'deskullDone':
      settle(msg.type, msg)
      break
    case 'error': {
      const reply = REPLY_FOR[msg.during]
      state.logs.push(`ERROR (${msg.during || 'worker'}): ${msg.message}`)
      if (reply) settle(reply, null, new Error(msg.message))
      else for (const r of [...pending.keys()]) settle(r, null, new Error(msg.message)) // crash: fail all
      break
    }
  }
}

function showBackend() {
  const c = state.caps
  if (c && !c.webgpu && !sessionStorage.getItem('gpuNoticeDismissed')) $('gpuNotice').hidden = false
  const pill = ui.backend
  pill.className = 'pill'
  if (c?.webgpu && state.settings.backend !== 'wasm') {
    pill.textContent = 'WebGPU'
    pill.classList.add('webgpu')
    pill.title = c.adapter || ''
  } else {
    pill.textContent = 'CPU'
    pill.classList.add('wasm')
    pill.title = `WebAssembly, ${c?.threads ?? 1} thread(s)${c?.crossOriginIsolated ? '' : ' (not cross-origin isolated)'}`
  }
}

// ---------------------------------------------------------------- loading a CT
async function openFile(file) {
  if (!file) return
  if (!/\.nii(\.gz)?$/i.test(file.name)) {
    showDialog('Unsupported file', '<p>Please open a NIfTI file (<code>.nii</code> or <code>.nii.gz</code>).</p>')
    return
  }
  try {
    setBusy(true)
    ui.location.textContent = `Loading ${file.name}…`
    stopDemo()
    await nv.loadVolumes([{ url: file, name: file.name, colormap: 'gray', calMin: huRange.min, calMax: huRange.max }])
    state.file = file
    state.original = null
    state.result = null
    state.lead = null
    ui.badge.hidden = true
    ui.saveBtn.disabled = true
    ui.empty.hidden = true
    ui.container.classList.remove('no-image')
    ui.hint.innerHTML = escapeHtml(file.name)
    updateLeadLabel()
    showHuRange()
    ui.location.textContent = 'Choose the model and lead, then press Run.'
    setOpacity()
  } catch (e) {
    showDialog('Could not open file', `<p>${escapeHtml(String(e?.message || e))}</p>`)
  } finally {
    setBusy(false)
  }
}

/** Remove the skull from a CT File in the worker: { file (the deskulled CT), ms }. */
async function deskullFile(original) {
  const buf = await original.arrayBuffer()
  const { ct, ms } = await callWorker({ type: 'deskull', file: buf }, [buf])
  return { file: new File([ct], original.name.replace(/\.nii(\.gz)?$/i, '') + '_deskulled.nii'), ms }
}

/** Swap the open CT for a copy without the skull; pressed again, go back to the original. */
async function toggleDeskull() {
  if (!state.file || state.busy) return
  if (state.original) return openFile(state.original)
  const original = state.file
  setBusy(true)
  state.logs = [`Deskull: ${original.name}`]
  let msg
  try {
    msg = await deskullFile(original)
  } catch (e) {
    ui.location.textContent = 'Deskulling failed.'
    showDialog('Deskulling failed', `<p>${escapeHtml(e.message)}</p>`)
    return
  } finally {
    setProgress(0)
    setBusy(false)
  }
  const { file } = msg
  await openFile(file)
  if (state.file !== file) return
  state.original = original
  setBusy(false)
  ui.location.textContent = `Skull removed in ${(msg.ms / 1000).toFixed(1)}s. Check the outline, then press Run.`
}

/** Files chosen or dropped together: a CT, an existing segmentation (by its name) for the open CT, or both. */
async function openFiles(files) {
  const base = (f) => (stripImageExtension(f.name) ?? '').toLowerCase()
  const usable = files.filter((f) => !base(f).endsWith('_leadmodel_segmentation'))
  const mask = usable.find((f) => base(f).endsWith('_segmentation'))
  const ct = usable.find((f) => !base(f).endsWith('_segmentation'))
  if (ct) {
    await openFile(ct)
    if (mask && state.file === ct) await openMask(mask)
  } else if (mask && state.file) await openMask(mask)
  else if (mask) showDialog('Open the CT first', '<p>This is a segmentation. Open its CT first, or choose both files together.</p>')
  else if (files.length) {
    showDialog('Lead model file', '<p>This is a lead model. Open the CT and its segmentation (<code>…_segmentation.nii.gz</code>) instead, and the lead model is fitted again.</p>')
  }
}

/** Use an existing segmentation of the open CT, so the lead model can be fitted without running the network. */
async function openMask(file) {
  if (!file || !state.file || state.busy) return
  setBusy(true)
  ui.location.textContent = `Loading ${file.name}…`
  try {
    const maskBytes = new Uint8Array(await file.arrayBuffer())
    await app.setLast(state.file, maskBytes) // also checks that it belongs to this CT
    await showItem({ file: state.file, maskBytes, maskName: file.name, result: null, lead: null }, { keepBusy: true })
  } catch (e) {
    ui.location.textContent = 'Could not use that segmentation.'
    showDialog('Could not use that segmentation', `<p>${escapeHtml(e.message)}</p>`)
    return
  } finally {
    setBusy(false)
  }
  if (state.settings.leadModel) await requestLeadModel()
  else ui.location.textContent = 'Segmentation loaded. Choose a lead to fit the lead model.'
}

// ---------------------------------------------------------------- running
/**
 * Segment a CT File in the worker; resolves with the worker's 'done' message. `name` is the CT the outputs are named
 * after: the original CT's, also when `file` is its deskulled copy (outputs never carry "_deskulled").
 */
async function segmentFile(file, folds, name = file.name) {
  const buf = await file.arrayBuffer()
  return callWorker({ type: 'run', file: buf, name, folds, settings: state.settings }, [buf])
}

async function runSegmentation(folds) {
  if (!state.file || state.busy) return
  setBusy(true)
  setProgress(0.01)
  state.logs = [`Run: ${state.file.name}, folds ${folds.join('+')}`]
  try {
    await finishRun(await segmentFile(state.file, folds, (state.original ?? state.file).name))
  } catch (e) {
    setBusy(false)
    setProgress(0)
    ui.location.textContent = 'Segmentation failed.'
    showDialog('Segmentation failed', `<p>${escapeHtml(e.message)}</p><p class="muted">Diagnostics has the full log.</p>`)
  }
}

async function finishRun(msg) {
  state.result = msg
  state.lead = null
  try {
    // Replace any previous mask overlay.
    while (nv.volumes.length > 1) await nv.removeVolume(nv.volumes.length - 1)
    const maskFile = new File([msg.maskNifti], msg.maskName)
    await nv.addVolume({ url: maskFile, name: msg.maskName, colormap: 'red', calMin: 0.5, calMax: 1, opacity: Number($('opacityMask').value) })
  } catch (e) {
    console.error(e)
  }
  const s = msg.stats
  const secs = (msg.timings.total / 1000).toFixed(1)
  ui.badge.textContent = `${msg.folds.length > 1 ? 'Ensemble' : `Fold ${msg.folds[0]}`} · ${(s.mask_mm3 / 1000).toFixed(2)} cm³ · ${secs}s`
  ui.badge.hidden = false
  ui.badge.title = `${s.mask_voxels} voxels; ${s.slices_run}/${s.slices_total} slices run; ${msg.backend}`
  ui.location.textContent = `Done in ${secs}s — ${s.mask_voxels.toLocaleString()} voxels.`
  ui.saveBtn.disabled = false
  setProgress(1)
  setTimeout(() => !state.busy && setProgress(0), 1500)
  setBusy(false)
  if (state.settings.leadModel) await requestLeadModel()
}

// ---------------------------------------------------------------- true-size lead model
function leadDiameter(type) {
  return type in LEAD_MODELS ? LEAD_MODELS[type] : Number(state.settings.leadDiameterCustom)
}

/** Name the lead slider after the lead shown in the viewer, else the one chosen in the toolbar. */
function updateLeadLabel() {
  const type = state.lead?.leadType || state.settings.leadModel
  const diameter = state.lead?.diameter ?? leadDiameter(type)
  const label = $('opacityLeadLabel')
  label.textContent = !type ? 'Lead Model: Off' : type === LEAD_MODEL_CUSTOM ? `Custom ${diameter.toFixed(2)} mm` : type
  label.title = label.textContent
}

/** Fit (or remove) the lead model for the current mask, using the lead type chosen in the toolbar. */
async function requestLeadModel() {
  const type = state.settings.leadModel
  if (!type) {
    if (state.lead) {
      state.lead = null
      if (nv.volumes.length > 2) await nv.removeVolume(2)
      updateBadge()
    }
    return
  }
  if (state.busy) return
  if (!state.result) {
    if (state.file) ui.location.textContent = 'Press Run, or Open an existing segmentation, to fit the lead model.'
    return
  }
  const diameter = leadDiameter(type)
  if (!(diameter >= 0.5 && diameter <= 3)) {
    ui.location.textContent = 'Set the custom lead diameter (0.5–3 mm) to fit the lead model.'
    return
  }
  ui.location.textContent = `Fitting ${type} lead model (${diameter.toFixed(2)} mm)…`
  try {
    const msg = await callWorker({ type: 'leadModel', leadType: type, diameter })
    if (!state.result.stats) msg.leadName = leadModelNameForMask(state.result.maskName) // existing segmentation
    await showLeadModel(msg)
  } catch (e) {
    ui.location.textContent = 'Lead model failed.'
    showDialog('Lead model failed', `<p>${escapeHtml(e.message)}</p>`)
  }
}

async function showLeadModel(msg) {
  state.lead = msg
  try {
    if (nv.volumes.length > 2) await nv.removeVolume(2)
    if (msg.voxels > 0) {
      const file = new File([msg.leadNifti], msg.leadName)
      await nv.addVolume({ url: file, name: msg.leadName, colormap: 'green', calMin: 0.5, calMax: 1, opacity: Number($('opacityLead').value) })
    }
  } catch (e) {
    console.error(e)
  }
  updateBadge()
  ui.location.textContent = msg.leads.length
    ? `Lead model: ${msg.leads.length} lead${msg.leads.length > 1 ? 's' : ''} · ${msg.leadType} · ${msg.diameter.toFixed(2)} mm — click the badge for details.`
    : 'Lead model: no lead could be fitted (each lead needs at least 200 mask voxels).'
}

function updateBadge() {
  updateLeadLabel()
  const r = state.result
  if (!r) return
  const s = r.stats
  const leads = state.lead ? ` · ${state.lead.leads.length} lead${state.lead.leads.length === 1 ? '' : 's'}` : ''
  ui.badge.hidden = false
  if (!s) {
    ui.badge.textContent = `Existing segmentation${leads}`
    ui.badge.title = r.maskName
    return
  }
  const secs = (r.timings.total / 1000).toFixed(1)
  ui.badge.textContent = `${r.folds.length > 1 ? 'Ensemble' : `Fold ${r.folds[0]}`} · ${(s.mask_mm3 / 1000).toFixed(2)} cm³${leads} · ${secs}s`
}

function showLeadDetails() {
  const L = state.lead
  if (!L) return
  const rows = L.leads.map((l, n) => `<tr><td>Lead ${n + 1}</td><td>${l.length_mm.toFixed(1)}</td><td>${l.n_slices}</td>` +
    `<td>${l.rms_mm.toFixed(2)}</td><td>${l.metal_hu.toFixed(0)} → ${l.brain_hu.toFixed(0)}</td></tr>`).join('')
  showDialog('Lead model', `
    <p><b>${escapeHtml(L.leadType)}</b> · ${L.diameter.toFixed(2)} mm diameter · ${L.voxels.toLocaleString()} voxels</p>
    ${L.leads.length ? `<table class="lead-table"><tr><th></th><th>Length (mm)</th><th>Slices</th><th>Centre-line scatter (mm)</th><th>Tip HU (metal → brain)</th></tr>${rows}</table>`
      : '<p>No lead could be fitted (each lead needs at least 200 mask voxels).</p>'}
    <p class="muted">A tube of the real lead diameter along each fitted centre line, from the top of the mask to the tip,
    where the CT along the line falls half-way from metal to brain.</p>`)
}

function download(bytes, name, type = 'application/gzip') {
  const url = URL.createObjectURL(new Blob([bytes], { type }))
  const a = Object.assign(document.createElement('a'), { href: url, download: name })
  document.body.append(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 10000)
}

function saveMask() {
  const r = state.result
  if (!r && !state.original) return
  const L = state.lead?.voxels ? state.lead : null
  if (!L && !state.original) return download(r.maskNifti, r.maskName)
  const list = document.createElement('div')
  list.className = 'save-list'
  const item = (label, sub, fn) => {
    const b = Object.assign(document.createElement('button'), { className: 'tb-btn', type: 'button' })
    b.innerHTML = `${escapeHtml(label)} <span>${escapeHtml(sub)}</span>`
    b.onclick = () => {
      fn()
      ui.dialog.close()
    }
    list.append(b)
  }
  if (state.original) {
    const ct = state.file
    item('Deskulled CT', `${ct.name}.gz`, async () => download(await gzip(new Uint8Array(await ct.arrayBuffer())), `${ct.name}.gz`))
  }
  if (r) item('Segmentation mask', r.maskName, () => download(r.maskNifti, r.maskName))
  if (L) item('Lead model', L.leadName, () => download(L.leadNifti, L.leadName))
  if (L) item('Segmentation + lead model', '2 files', () => {
    download(r.maskNifti, r.maskName)
    setTimeout(() => download(L.leadNifti, L.leadName), 300)
  })
  showDialog('Save', list)
}

// ---------------------------------------------------------------- showing a CT + mask (+ lead model)
/** Load a CT with its mask and lead model into the viewer and make it the current result (Save works). */
async function showItem({ file, maskBytes, maskName, result, lead }, { keepBusy = false } = {}) {
  const wasBusy = state.busy
  if (!keepBusy) setBusy(true)
  try {
    stopDemo()
    await nv.loadVolumes([{ url: file, name: file.name, colormap: 'gray', calMin: huRange.min, calMax: huRange.max }])
    if (maskBytes) {
      await nv.addVolume({ url: new File([maskBytes], maskName), name: maskName, colormap: 'red', calMin: 0.5, calMax: 1, opacity: Number($('opacityMask').value) })
    }
    if (lead?.voxels) {
      await nv.addVolume({ url: new File([lead.leadNifti], lead.leadName), name: lead.leadName, colormap: 'green', calMin: 0.5, calMax: 1, opacity: Number($('opacityLead').value) })
    }
  } catch (e) {
    console.error(e)
  }
  if (file !== state.file) state.original = null
  state.file = file
  state.result = result ? { ...result, maskName } : { maskNifti: maskBytes, maskName, stats: null }
  state.lead = lead || null
  ui.empty.hidden = true
  ui.container.classList.remove('no-image')
  ui.hint.textContent = file.name
  setOpacity()
  updateLeadLabel()
  showHuRange()
  updateBadge()
  if (!keepBusy) setBusy(wasBusy)
}

// ---------------------------------------------------------------- UI helpers
function setBusy(busy) {
  state.busy = busy
  if (batch?.isRunning()) busy = true // nothing else may start while a batch runs
  ui.modelSelect.disabled = busy
  ui.runBtn.disabled = busy || !state.file
  ui.runBtn.title = state.file ? `Segment ${state.file.name}` : 'Open a CT first'
  ui.deskullBtn.disabled = busy || !state.file
  ui.deskullBtn.textContent = state.original ? 'Undo deskull' : 'Deskull'
  ui.deskullBtn.title = state.original ? 'Go back to the CT with its skull' : 'Remove the skull from the open CT'
  ui.leadSelect.disabled = busy
  ui.openBtn.disabled = busy
  ui.settingsBtn.disabled = busy
  ui.saveBtn.disabled = busy || !(state.result || state.original)
  ui.progress.hidden = !busy && ui.progress.value <= 0
}
function setProgress(p) {
  ui.progress.value = p
  ui.progress.hidden = p <= 0
}
const OPACITY_SLIDERS = ['opacityCt', 'opacityMask', 'opacityLead'] // volume 0 = CT, 1 = mask, 2 = lead model
const opacityJobs = [{}, {}, {}]

/**
 * Apply a slider to its own volume only. Each update is a GPU rebuild, so while one is running only the latest
 * value is kept and applied next: dragging never builds up a queue of stale updates.
 */
function applyOpacity(index) {
  const job = opacityJobs[index]
  job.want = Number($(OPACITY_SLIDERS[index]).value)
  if (job.running || !nv.volumes[index]) return
  job.running = true
  const step = async () => {
    while (nv.volumes[index] && job.want !== job.applied) {
      const v = job.want
      try {
        await nv.setVolume(index, { opacity: v })
      } catch (e) {
        console.error(e)
        break
      }
      job.applied = v
    }
    job.running = false
  }
  step()
}

/** After loading volumes: bring every layer to its slider's value. */
function setOpacity() {
  for (let i = 0; i < 3; i++) {
    opacityJobs[i].applied = undefined
    applyOpacity(i)
  }
}
// ---------------------------------------------------------------- CT display range (HU)
/** Put huRange in the footer boxes (but never overwrite one that is being typed in). */
function showHuRange() {
  $('huRange').hidden = !state.file
  for (const [id, v] of [['huMin', huRange.min], ['huMax', huRange.max]]) {
    if (document.activeElement !== $(id)) $(id).value = Math.round(v)
    $(id).setCustomValidity('')
  }
}

async function setHuRange(min, max) {
  Object.assign(huRange, { min, max })
  showHuRange()
  if (nv.volumes[0]) await nv.setVolume(0, { calMin: min, calMax: max })
}

/** Apply the typed range, or mark the box when it isn't a valid one. */
function applyHuInputs(changed) {
  const [min, max] = [$('huMin'), $('huMax')].map((el) => (el.value === '' ? NaN : Number(el.value)))
  if (!(min < max)) {
    changed.setCustomValidity('The first HU value must be lower than the second.')
    return
  }
  setHuRange(min, max).catch(console.error)
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c])
}

function showDialog(title, html, actions = []) {
  $('dialogTitle').textContent = title
  const body = $('dialogBody')
  if (typeof html === 'string') body.innerHTML = html
  else body.replaceChildren(html)
  const bar = $('dialogActions')
  bar.replaceChildren()
  for (const { label, primary, onClick } of actions) {
    const b = Object.assign(document.createElement('button'), { className: `tb-btn${primary ? ' primary' : ''}`, textContent: label, type: 'button' })
    b.onclick = () => onClick?.(b)
    bar.append(b)
  }
  if (!ui.dialog.open) ui.dialog.showModal()
}

function showSettings() {
  const form = $('settingsTemplate').content.firstElementChild.cloneNode(true)
  const fields = form.querySelectorAll('[name]')
  for (const el of fields) {
    const v = state.settings[el.name]
    if (el.type === 'checkbox') el.checked = !!v
    else el.value = v
  }
  showDialog('Segmentation settings', form, [
    {
      label: 'Restore defaults',
      onClick: () => {
        state.settings = { ...DEFAULT_SETTINGS }
        saveSettings()
        showBackend()
        showCrosshairs()
        syncLeadSelect()
        ui.modelSelect.value = state.settings.folds
        requestLeadModel()
        showSettings()
      },
    },
    {
      label: 'Save',
      primary: true,
      onClick: () => {
        for (const el of fields) {
          if (el.type === 'checkbox') state.settings[el.name] = el.checked
          else if (el.type === 'number') state.settings[el.name] = Number(el.value)
          else state.settings[el.name] = el.value
        }
        const leadChanged = state.settings.leadModel === LEAD_MODEL_CUSTOM && state.lead?.diameter !== Number(state.settings.leadDiameterCustom)
        saveSettings()
        showBackend()
        syncLeadSelect()
        ui.dialog.close()
        if (leadChanged) requestLeadModel()
      },
    },
  ])
}

function diagnosticsText() {
  const c = state.caps || {}
  const r = state.result
  const lines = [
    `LeadSeg diagnostics — ${new Date().toISOString()}`,
    `Browser: ${navigator.userAgent}`,
    `WebGPU: ${c.webgpu ? `yes (${c.adapter}; max buffer ${c.maxBufferMB} MB)` : `no${c.webgpuError ? ` (${c.webgpuError})` : ''}`}`,
    `Cross-origin isolated: ${c.crossOriginIsolated ? 'yes' : 'no'}; WASM threads: ${c.threads}`,
    `Settings: ${JSON.stringify(state.settings)}`,
  ]
  if (state.lead) lines.push(`Lead model: ${state.lead.leadType}, ${state.lead.diameter} mm, ${state.lead.leads.length} lead(s), ${state.lead.voxels} voxels`)
  if (r && !r.stats) lines.push(`Existing segmentation: ${r.maskName}`)
  else if (r) {
    lines.push(`Last run: folds ${r.folds.join('+')}, ${r.backend}`)
    lines.push(`Timings (ms): ${JSON.stringify(r.timings)}`)
    const { gap_fill_slices, ...stats } = r.stats
    lines.push(`Stats: ${JSON.stringify({ ...stats, gap_fill_slices: gap_fill_slices.length })}`)
  }
  if (state.logs.length) lines.push('', 'Log:', ...state.logs)
  return lines.join('\n')
}

function showDiagnostics() {
  const text = diagnosticsText()
  showDialog('Diagnostics', `<div class="diag">${escapeHtml(text)}</div>`, [
    {
      label: 'Copy report',
      primary: true,
      onClick: async (b) => {
        await navigator.clipboard.writeText(text)
        b.textContent = 'Copied'
      },
    },
  ])
}

function showAbout() {
  showDialog('About LeadSeg', `
    <p>Segments DBS leads in a <b>post-operative CT</b> (remove the skull first with <b>Deskull</b>) with a 2D U-Net and 3D
    post-processing (threshold, then filling slices where a lead was missed).</p>
    <p>Everything runs on this computer: the model runs on your GPU (WebGPU) or CPU, and the CT is never uploaded.
    The model is downloaded once and then cached by the browser.</p>
    <p><b>Mouse / trackpad:</b> click sets the crosshair, click-and-drag moves the view (rotates the 3D view),
    pinch or Ctrl + scroll zooms, scroll changes slice, right-drag does the selected toolbar action.
    The reset button restores the view. Press <b>V</b> to cycle views.</p>
    <p class="muted">Research use only — not for clinical decisions.</p>
    <p class="muted">Viewer: <a href="https://github.com/niivue/niivue" target="_blank" rel="noopener">NiiVue</a>.
    Inference: <a href="https://onnxruntime.ai" target="_blank" rel="noopener">ONNX Runtime Web</a>.
    Deskulling: <a href="https://brainchop.org" target="_blank" rel="noopener">Brainchop</a> MindGrab (MIT; Fani et al., NeuroImage 2026).
    Interface inspired by <a href="https://brainchop.org" target="_blank" rel="noopener">brainchop.org</a> (MIT).
    Home-page brain: MNI ICBM 2009 template surface, © 1993–2009 Louis Collins, McConnell Brain Imaging Centre,
    Montreal Neurological Institute, McGill University.</p>`)
}

// ---------------------------------------------------------------- wiring
function syncLeadSelect() {
  ui.leadSelect.value = state.settings.leadModel || ''
  ui.leadSelect.classList.toggle('on', !!state.settings.leadModel)
  const custom = ui.leadSelect.querySelector('option[value="Custom"]')
  updateLeadLabel()
  custom.textContent = `Custom · ${Number(state.settings.leadDiameterCustom).toFixed(2)} mm`
}
syncLeadSelect()

function askCustomDiameter(onDone) {
  const wrap = document.createElement('div')
  wrap.className = 'settings'
  wrap.innerHTML = `<label>Lead diameter (mm) <input type="number" step="0.01" min="0" max="3" value="${Number(state.settings.leadDiameterCustom).toFixed(2)}" /></label>
    <p class="note">The real (not CT-bloomed) diameter from the lead's spec sheet, 0.5–3 mm.</p>`
  const input = wrap.querySelector('input')
  input.oninput = () => input.setCustomValidity('')
  showDialog('Custom lead model', wrap, [{
    label: 'Apply',
    primary: true,
    onClick: () => {
      const v = Number(input.value)
      if (!(v >= 0.5 && v <= 3)) {
        input.setCustomValidity('Enter the lead diameter, 0.5–3 mm')
        input.reportValidity()
        input.focus()
        return
      }
      state.settings.leadDiameterCustom = v
      ui.dialog.close()
      onDone()
    },
  }])
  input.select()
}

ui.leadSelect.addEventListener('change', () => {
  const v = ui.leadSelect.value
  const apply = () => {
    state.settings.leadModel = v
    saveSettings()
    syncLeadSelect()
    requestLeadModel()
  }
  if (v === LEAD_MODEL_CUSTOM) askCustomDiameter(apply)
  else apply()
})
ui.badge.onclick = showLeadDetails
$('copyUrlBtn').onclick = async (e) => {
  await navigator.clipboard.writeText(location.href).catch(() => {})
  e.currentTarget.textContent = 'Copied'
}
$('gpuNoticeClose').onclick = () => {
  $('gpuNotice').hidden = true
  sessionStorage.setItem('gpuNoticeDismissed', '1')
}
ui.dialog.addEventListener('close', syncLeadSelect) // e.g. the custom-diameter dialog was dismissed

// The model menu only chooses; Run starts the segmentation.
ui.modelSelect.value = state.settings.folds
if (!ui.modelSelect.value) ui.modelSelect.value = '1'
// A release bundle may ship only some folds: grey out choices whose models are not there.
fetch('/models/manifest.json', { cache: 'no-cache' })
  .then((r) => r.json())
  .then((m) => {
    const have = (f) => `fold${f}.fp32.onnx` in (m.models || {})
    for (const opt of ui.modelSelect.options) {
      const ok = opt.value.split(',').every(have)
      opt.disabled = !ok
      if (!ok && !opt.textContent.includes('(not included)')) opt.textContent += ' (not included)'
    }
    if (ui.modelSelect.selectedOptions[0]?.disabled) {
      ui.modelSelect.value = [...ui.modelSelect.options].find((o) => !o.disabled)?.value ?? ''
    }
  })
  .catch(() => {})
ui.modelSelect.addEventListener('change', () => {
  state.settings.folds = ui.modelSelect.value
  saveSettings()
})
ui.deskullBtn.onclick = toggleDeskull
ui.runBtn.onclick = () => runSegmentation(ui.modelSelect.value.split(',').map(Number))
// ---------------------------------------------------------------- batch
const app = {
  folds: () => ui.modelSelect.value.split(',').map(Number),
  foldsLabel: () => ui.modelSelect.selectedOptions[0]?.textContent || '',
  lead: () => (state.settings.leadModel ? { type: state.settings.leadModel, diameter: leadDiameter(state.settings.leadModel) } : null),
  leadDiameter: (type) => leadDiameter(type),
  validDiameter: (d) => d >= 0.5 && d <= 3,
  deskull: (file) => deskullFile(file),
  segment: (file, folds, name) => segmentFile(file, folds, name),
  fitLead: (type, diameter) => callWorker({ type: 'leadModel', leadType: type, diameter }),
  async setLast(file, maskBytes) {
    const buf = await file.arrayBuffer()
    const mask = maskBytes.slice().buffer
    return callWorker({ type: 'setLast', file: buf, mask, name: file.name }, [buf, mask])
  },
  showItem,
  setBusy: (b) => {
    if (b) state.logs = []
    setBusy(b)
    if (!b) setProgress(0)
  },
  onProgress: (fn) => {
    progressListeners.add(fn)
    return () => progressListeners.delete(fn)
  },
  log: (m) => state.logs.push(m),
  download,
  showDialog: (t, h) => showDialog(t, h),
  confirm: (title, html, okLabel) => new Promise((resolve) => {
    let ok = false
    showDialog(title, html, [{ label: okLabel, primary: true, onClick: () => { ok = true; ui.dialog.close() } }])
    ui.dialog.addEventListener('close', () => resolve(ok), { once: true })
  }),
}
batch = initBatch(app)
// The batch panel shows the toolbar's model and lead; keep it current.
ui.modelSelect.addEventListener('change', () => batch.refresh())
ui.leadSelect.addEventListener('change', () => setTimeout(() => batch.refresh(), 0))

function chooseOpen() {
  const list = document.createElement('div')
  list.className = 'save-list'
  const item = (label, sub, fn) => {
    const btn = Object.assign(document.createElement('button'), { className: 'tb-btn', type: 'button' })
    btn.innerHTML = `${escapeHtml(label)} <span>${escapeHtml(sub)}</span>`
    btn.onclick = () => {
      ui.dialog.close()
      fn()
    }
    list.append(btn)
  }
  item('CT file…', '.nii / .nii.gz', () => ui.fileInput.click())
  if (state.file) item('Segmentation…', 'use an existing one for this CT', () => $('maskInput').click())
  item('Folder (batch)…', 'segment every CT in a folder', () => batch.pickFolder())
  showDialog('Open', list)
}
ui.openBtn.onclick = chooseOpen
$('emptyOpenBtn').onclick = () => ui.fileInput.click()
$('emptyFolderBtn').onclick = () => batch.pickFolder()
$('footerOpenBtn').onclick = chooseOpen
ui.fileInput.onchange = () => {
  openFiles([...ui.fileInput.files])
  ui.fileInput.value = ''
}
$('maskInput').onchange = () => {
  openMask($('maskInput').files[0])
  $('maskInput').value = ''
}
ui.saveBtn.onclick = saveMask
ui.settingsBtn.onclick = showSettings
$('diagnosticsBtn').onclick = showDiagnostics
$('aboutBtn').onclick = showAbout
for (const id of ['huMin', 'huMax']) {
  const el = $(id)
  el.onchange = () => applyHuInputs(el) // Enter, the arrows, or leaving the box
  el.oninput = () => el.setCustomValidity('')
  el.onblur = showHuRange // an invalid entry goes back to the current range
}
$('huReset').onclick = () => setHuRange(CT_CLIP_MIN, CT_CLIP_MAX).catch(console.error)
OPACITY_SLIDERS.forEach((id, i) => ($(id).oninput = () => applyOpacity(i)))

for (const b of document.querySelectorAll('#dragSegmented button')) {
  b.onclick = () => {
    for (const o of document.querySelectorAll('#dragSegmented button')) o.classList.toggle('active', o === b)
    nv.secondaryDragMode = Number(b.dataset.drag)
  }
}
const CROSSHAIR_WIDTH = nv.crosshairWidth
function showCrosshairs() {
  const on = state.settings.crosshairs
  nv.crosshairWidth = on ? CROSSHAIR_WIDTH : 0 // 0 hides them in the slices
  nv.is3DCrosshairVisible = on
  $('crosshairBtn').setAttribute('aria-pressed', String(on))
  $('crosshairBtn').title = on ? 'Hide crosshairs' : 'Show crosshairs'
}
showCrosshairs()
$('crosshairBtn').onclick = () => {
  state.settings.crosshairs = !state.settings.crosshairs
  saveSettings()
  showCrosshairs()
}
$('shadingBtn').onclick = (e) => {
  const on = e.currentTarget.getAttribute('aria-pressed') !== 'true'
  e.currentTarget.setAttribute('aria-pressed', String(on))
  nv.volumeIllumination = on ? 0.5 : 0
}
$('resetViewBtn').onclick = () => {
  nv.azimuth = initialView.azimuth
  nv.elevation = initialView.elevation
  nv.pan2Dxyzmm = [...initialView.pan]
  nv.scaleMultiplier = initialView.scale
}

// Drag and drop anywhere on the page.
let dragDepth = 0
window.addEventListener('dragenter', (e) => {
  e.preventDefault()
  if (++dragDepth === 1) {
    ui.container.classList.add('dragover')
    ui.dropHint.hidden = false
  }
})
window.addEventListener('dragleave', () => {
  if (--dragDepth <= 0) {
    dragDepth = 0
    ui.container.classList.remove('dragover')
    ui.dropHint.hidden = true
  }
})
window.addEventListener('dragover', (e) => e.preventDefault())
window.addEventListener('drop', (e) => {
  e.preventDefault()
  dragDepth = 0
  ui.container.classList.remove('dragover')
  ui.dropHint.hidden = true
  if (state.busy) return
  const dt = e.dataTransfer
  const files = [...(dt?.files ?? [])]
  sourceFromDrop(dt).then((src) => (src ? batch.open(src) : openFiles(files)))
})

setBusy(false)
