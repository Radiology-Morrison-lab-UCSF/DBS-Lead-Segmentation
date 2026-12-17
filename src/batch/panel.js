// Batch mode: segment every matching CT in a folder.
//
// The panel docks on the right of the viewer. It lists the CTs that match the pattern, runs them one after
// another with the model chosen in the toolbar and the lead type chosen per CT, and writes `<ct>[_tag]_segmentation.nii.gz` (and the
// lead model) next to each CT when the browser may write to the folder, or collects them into a ZIP otherwise.
import { batchMaskName, DEFAULT_BATCH_PATTERN, formatRemainingTime, leadModelNameForMask, sanitizeOutputTag, selectBatchFiles, stripImageExtension } from './names.js'
import { canPickDirectory, sourceFromDirectoryHandle, sourceFromFileList } from './source.js'
import { makeZip } from './zip.js'
import { gzip } from '../pipeline/nifti.js'
import { LEAD_MODEL_CUSTOM, LEAD_MODELS } from '../pipeline/leadmodel.js'

const KEY = 'dbs-lead-seg-batch-v1'
const DESKULLED = '_deskulled'
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c])
const dirOf = (rel) => (rel.includes('/') ? rel.slice(0, rel.lastIndexOf('/') + 1) : '')
const baseOf = (rel) => rel.slice(rel.lastIndexOf('/') + 1)

export function initBatch(app) {
  const panel = document.getElementById('batchPanel')
  const folderInput = document.getElementById('folderInput')
  const saved = (() => {
    try {
      return JSON.parse(localStorage.getItem(KEY) || '{}')
    } catch {
      return {}
    }
  })()
  const b = {
    source: null,
    pattern: saved.pattern ?? DEFAULT_BATCH_PATTERN,
    tag: saved.tag ?? '',
    skipExisting: saved.skipExisting ?? true,
    deskull: saved.deskull ?? false,
    saveDeskulled: saved.saveDeskulled ?? false,
    rows: [],
    running: false,
    stop: false,
    zip: [],
    summary: null,
  }
  window.__dbsBatch = b // for the e2e test
  const persist = () => localStorage.setItem(KEY, JSON.stringify({ pattern: b.pattern, tag: b.tag, skipExisting: b.skipExisting, deskull: b.deskull, saveDeskulled: b.saveDeskulled }))

  // ------------------------------------------------------------ opening a folder
  async function pickFolder() {
    if (canPickDirectory()) {
      try {
        const handle = await window.showDirectoryPicker({ id: 'dbs-batch', mode: 'readwrite' })
        await open(await sourceFromDirectoryHandle(handle))
      } catch (e) {
        if (e?.name !== 'AbortError') app.showDialog('Could not open folder', `<p>${esc(e?.message || e)}</p>`)
      }
    } else folderInput.click()
  }
  folderInput.onchange = async () => {
    if (folderInput.files.length) await open(sourceFromFileList([...folderInput.files]))
    folderInput.value = ''
  }

  async function open(source) {
    if (b.running) return
    b.source = source
    b.zip = []
    b.summary = null
    rescan()
    show(true)
  }

  /** A saved deskulled CT is not a CT of its own while the CT it came from is there too. */
  function isDeskulledCopy(rel) {
    const base = stripImageExtension(rel)
    if (!base.endsWith(DESKULLED)) return false
    const original = base.slice(0, -DESKULLED.length)
    return ['.nii.gz', '.nii'].some((ext) => b.source.files.has(original + ext))
  }

  function rescan() {
    const prev = new Map(b.rows.map((r) => [r.rel, r]))
    const rels = selectBatchFiles([...b.source.files.keys()], b.pattern).filter((rel) => !isDeskulledCopy(rel))
    const defaultLead = app.lead()?.type ?? '' // new rows start with the toolbar's lead type
    b.rows = rels.map((rel) => {
      const nrrd = /\.nrrd$/i.test(rel)
      const old = prev.get(rel)
      return {
        rel,
        nrrd,
        checked: !nrrd && (old?.checked ?? true),
        lead: old?.lead ?? defaultLead,
        customDiameter: old?.customDiameter ?? app.leadDiameter(LEAD_MODEL_CUSTOM), // used when lead is Custom
        status: nrrd ? 'unsupported' : 'pending',
        info: nrrd ? 'NRRD: convert to NIfTI' : '',
      }
    })
    render()
  }

  function show(on) {
    panel.hidden = !on
    document.body.classList.toggle('batch-open', on)
    window.dispatchEvent(new Event('resize')) // the viewer resizes to the remaining width
  }

  // ------------------------------------------------------------ rendering
  function render() {
    if (!b.source) return
    const sel = b.rows.filter((r) => r.checked)
    const writes = b.source.kind === 'fs'
    const done = b.rows.filter((r) => ['done', 'skipped', 'failed'].includes(r.status)).length
    panel.innerHTML = `
      <div class="bp-head">
        <div><div class="bp-title">Batch</div><div class="bp-sub" title="${esc(b.source.name)}">📁 ${esc(b.source.name)} · ${b.source.files.size} files</div></div>
        <button class="tb-icon-btn bp-close" title="Close batch panel" ${b.running ? 'disabled' : ''}>×</button>
      </div>
      <div class="bp-opts">
        <label>File pattern <input id="bpPattern" value="${esc(b.pattern)}" spellcheck="false" ${b.running ? 'disabled' : ''} /></label>
        <label>Output tag <input id="bpTag" value="${esc(b.tag)}" placeholder="optional, e.g. fold1" spellcheck="false" ${b.running ? 'disabled' : ''} /></label>
        <label class="check"><input id="bpSkip" type="checkbox" ${b.skipExisting ? 'checked' : ''} ${b.running ? 'disabled' : ''} /> Skip CTs that already have a mask</label>
        <label class="check"><input id="bpDeskull" type="checkbox" ${b.deskull ? 'checked' : ''} ${b.running ? 'disabled' : ''} /> Deskull first</label>
        ${b.deskull && writes ? `<label class="check bp-sub-opt"><input id="bpSaveDeskulled" type="checkbox" ${b.saveDeskulled ? 'checked' : ''} ${b.running ? 'disabled' : ''} /> Save the deskulled CTs</label>` : ''}
        <div class="bp-note">
          Model <b>${esc(app.foldsLabel())}</b> <span class="muted">(toolbar)</span> · lead model chosen per CT below<br />
          Saves as <code>${esc(batchMaskName('CT.nii.gz', b.tag).replace(/^CT/, '<ct>'))}</code>
          ${writes ? 'next to each CT.' : 'into one <b>.zip</b> download (this browser cannot write into folders).'}
        </div>
      </div>
      <div class="bp-list-head">
        <label class="check"><input id="bpAll" type="checkbox" ${sel.length && sel.length === b.rows.filter((r) => !r.nrrd).length ? 'checked' : ''} ${b.running ? 'disabled' : ''} /> ${sel.length} of ${b.rows.length} CTs selected</label>
        <label class="bp-setall">Set all <select id="bpAllLead" ${b.running || !b.rows.length ? 'disabled' : ''}>
          <option value="" disabled selected>lead…</option>${leadOptions(null)}</select></label>
      </div>
      <div class="bp-list" id="bpList">
        ${b.rows.length ? b.rows.map((r, i) => rowHtml(r, i)).join('') : `<div class="bp-empty">No files match <code>${esc(b.pattern || '*')}</code> (.nii, .nii.gz).</div>`}
      </div>
      <div class="bp-foot">
        <div class="bp-progress" ${b.running || b.summary ? '' : 'hidden'}>
          <progress id="bpProgress" max="1" value="${b.rows.length ? done / Math.max(1, sel.length) : 0}"></progress>
          <span id="bpStatus">${esc(b.summary || '')}</span>
        </div>
        <div class="bp-actions">
          ${b.zip.length && !b.running ? '<button class="tb-btn" id="bpZip">Download .zip</button>' : ''}
          ${b.summary ? '<button class="tb-btn" id="bpCsv">Summary CSV</button>' : ''}
          <button class="tb-btn primary" id="bpStart" ${!b.running && !sel.length ? 'disabled' : ''} ${b.stop ? 'disabled' : ''}>
            ${b.running ? (b.stop ? 'Stopping after current CT…' : 'Stop after current CT') : `Segment ${sel.length} CT${sel.length === 1 ? '' : 's'}`}
          </button>
        </div>
      </div>`
    wire()
  }

  /** <option>s for the lead types; `selected` marks one (null: none). */
  function leadOptions(selected) {
    const SHORT = { 'Medtronic 3389 / 3387': 'Medtronic 3389/87', 'Boston Scientific Vercise': 'Boston Vercise', 'Abbott Infinity': 'Abbott Infinity' }
    const opt = (value, label, title) =>
      `<option value="${esc(value)}" title="${esc(title)}"${value === selected ? ' selected' : ''}>${esc(label)}</option>`
    return [
      opt('', 'No lead model', 'No true-size lead model for this CT'),
      ...Object.entries(LEAD_MODELS).map(([name, d]) => opt(name, SHORT[name] ?? name, `${name}, ${d.toFixed(2)} mm`)),
      opt(LEAD_MODEL_CUSTOM, 'Custom…', 'Custom diameter: type it in the mm box'),
    ].join('')
  }

  function rowHtml(r, i) {
    const icon = { pending: '', running: '<span class="bp-spin"></span>', done: '✓', skipped: '↷', failed: '!', unsupported: '–', stopped: '' }[r.status]
    return `<div class="bp-row ${r.status}${r.item ? ' viewable' : ''}" data-i="${i}" title="${esc(r.error || r.rel)}">
      <input type="checkbox" ${r.checked ? 'checked' : ''} ${b.running || r.nrrd ? 'disabled' : ''} />
      <span class="bp-icon">${icon}</span>
      <span class="bp-text">
        <span class="bp-name"><span class="bp-dir">${esc(dirOf(r.rel))}</span>${esc(baseOf(r.rel))}</span>
        <span class="bp-info">${esc(r.info || '')}</span>
      </span>
      <span class="bp-leadcell">
        <select class="bp-lead" aria-label="Lead type for ${esc(baseOf(r.rel))}" ${b.running || r.nrrd ? 'disabled' : ''}>${leadOptions(r.lead)}</select>
        ${r.lead === LEAD_MODEL_CUSTOM ? `<input class="bp-diam${app.validDiameter(r.customDiameter) ? '' : ' invalid'}" type="number" step="0.01" min="0" max="3"
          value="${Number(r.customDiameter).toFixed(2)}" title="Custom lead diameter (mm), 0.5–3" aria-label="Custom diameter (mm)" ${b.running ? 'disabled' : ''} /><span class="bp-mm">mm</span>` : ''}
      </span>
    </div>`
  }

  function updateRow(i) {
    const el = panel.querySelector(`.bp-row[data-i="${i}"]`)
    if (el) el.outerHTML = rowHtml(b.rows[i], i)
  }

  let patternTimer = 0 // pending while the file pattern is being typed
  function applyPattern() {
    clearTimeout(patternTimer)
    patternTimer = 0
    b.pattern = panel.querySelector('#bpPattern').value
    persist()
    rescan()
  }

  function wire() {
    panel.querySelector('.bp-close').onclick = () => show(false)
    const pat = panel.querySelector('#bpPattern')
    pat.oninput = () => {
      clearTimeout(patternTimer)
      patternTimer = setTimeout(() => {
        applyPattern()
        const p = panel.querySelector('#bpPattern')
        p.focus()
        p.setSelectionRange(p.value.length, p.value.length)
      }, 250)
    }
    const tag = panel.querySelector('#bpTag')
    tag.onchange = () => {
      b.tag = sanitizeOutputTag(tag.value)
      persist()
      render()
    }
    panel.querySelector('#bpSkip').onchange = (e) => {
      b.skipExisting = e.target.checked
      persist()
    }
    panel.querySelector('#bpDeskull').onchange = (e) => {
      b.deskull = e.target.checked
      persist()
      render()
    }
    const saveDeskulled = panel.querySelector('#bpSaveDeskulled')
    if (saveDeskulled) {
      saveDeskulled.onchange = (e) => {
        b.saveDeskulled = e.target.checked
        persist()
      }
    }
    panel.querySelector('#bpAll').onchange = (e) => {
      for (const r of b.rows) if (!r.nrrd) r.checked = e.target.checked
      render()
    }
    panel.querySelector('#bpAllLead').onchange = (e) => {
      for (const r of b.rows) if (!r.nrrd) r.lead = e.target.value
      render()
    }
    panel.querySelector('#bpList').onchange = (e) => {
      const i = Number(e.target.closest('.bp-row')?.dataset.i)
      if (e.target.classList.contains('bp-lead')) {
        b.rows[i].lead = e.target.value
        updateRow(i) // shows / hides the custom mm box
        if (e.target.value === LEAD_MODEL_CUSTOM) panel.querySelector(`.bp-row[data-i="${i}"] .bp-diam`)?.select()
      } else if (e.target.classList.contains('bp-diam')) {
        b.rows[i].customDiameter = Number(e.target.value)
        e.target.classList.toggle('invalid', !app.validDiameter(b.rows[i].customDiameter))
      }
    }
    panel.querySelector('#bpList').oninput = (e) => {
      if (!e.target.classList.contains('bp-diam')) return
      const r = b.rows[Number(e.target.closest('.bp-row').dataset.i)]
      r.customDiameter = Number(e.target.value)
      e.target.classList.toggle('invalid', !app.validDiameter(r.customDiameter))
    }
    panel.querySelector('#bpList').onclick = (e) => {
      const row = e.target.closest('.bp-row')
      if (!row || ['SELECT', 'OPTION'].includes(e.target.tagName) || e.target.classList.contains('bp-diam')) return
      const r = b.rows[Number(row.dataset.i)]
      if (e.target.type === 'checkbox') {
        r.checked = e.target.checked
        render()
      } else if (r.item && !b.running) app.showItem(r.item)
    }
    panel.querySelector('#bpStart').onclick = () => (b.running ? requestStop() : start())
    const zipBtn = panel.querySelector('#bpZip')
    if (zipBtn) zipBtn.onclick = downloadZip
    const csvBtn = panel.querySelector('#bpCsv')
    if (csvBtn) csvBtn.onclick = downloadCsv
  }

  function setOverall(frac, label) {
    const p = panel.querySelector('#bpProgress')
    const s = panel.querySelector('#bpStatus')
    if (p) p.value = frac
    if (s) s.textContent = label
  }

  // ------------------------------------------------------------ running
  function requestStop() {
    b.stop = true
    render()
  }

  async function start() {
    if (b.running) return
    if (patternTimer) applyPattern() // a rescan during the run would replace the rows being processed
    const rows = b.rows.filter((r) => r.checked)
    if (!rows.length) return
    const needDiameter = rows.filter((r) => r.lead === LEAD_MODEL_CUSTOM && !app.validDiameter(r.customDiameter))
    if (needDiameter.length) {
      app.showDialog('Custom lead diameter needed',
        `<p>Enter the lead diameter (0.5–3 mm) in the mm box for:</p><ul>${needDiameter.map((r) => `<li>${esc(r.rel)}</li>`).join('')}</ul>`)
      return
    }
    if (b.source.kind === 'fs' && !(await b.source.requestWrite())) {
      const ok = await app.confirm('No write access',
        '<p>The browser was not allowed to write into this folder. Collect the masks into a <b>.zip</b> download instead?</p>', 'Use .zip')
      if (!ok) return
    }
    const folds = app.folds()
    const { tag, deskull, saveDeskulled } = b
    const writes = b.source.kind === 'fs' && b.source.writable
    b.running = true
    b.stop = false
    b.zip = []
    b.summary = null
    for (const r of rows) Object.assign(r, { status: 'pending', info: '', error: '', item: null, stats: null, deskulled: false, leads: null, seconds: null })
    app.setBusy(true)
    render()
    const counts = { segmented: 0, skipped: 0, failed: 0 }
    const t0 = performance.now()
    let fracInCt = 0
    let current = 0
    let phase = [0, 1] // the part of a CT's progress that the running step covers
    const n = rows.length
    const label = (i) => {
      const overall = (i + fracInCt) / n
      const elapsed = (performance.now() - t0) / 1000
      const eta = overall >= 0.02 && elapsed >= 10 ? ` · ${formatRemainingTime((elapsed / overall) * (1 - overall))} left` : ''
      setOverall(overall, `CT ${Math.min(i + 1, n)} of ${n}${eta}`)
    }
    const offProgress = app.onProgress((p) => {
      fracInCt = phase[0] + p * (phase[1] - phase[0])
      label(current)
    })
    const output = async (rel, bytes) => {
      if (writes) await b.source.write(rel, bytes)
      else b.zip.push({ path: rel, data: bytes })
    }

    for (const [i, r] of rows.entries()) {
      current = i
      if (b.stop) break
      const idx = b.rows.indexOf(r)
      r.status = 'running'
      r.info = 'segmenting…'
      fracInCt = 0
      phase = [0, 1]
      updateRow(idx)
      label(i)
      const ts = performance.now()
      const lead = r.lead ? { type: r.lead, diameter: r.lead === LEAD_MODEL_CUSTOM ? r.customDiameter : app.leadDiameter(r.lead) } : null
      r.leadUsed = lead
      const maskName = batchMaskName(baseOf(r.rel), tag)
      const maskRel = dirOf(r.rel) + maskName
      try {
        const file = await b.source.getFile(r.rel)
        let ct = file // what is segmented: the CT itself, or a deskulled copy
        let maskBytes
        let result = null
        if (b.skipExisting && b.source.exists(maskRel)) {
          maskBytes = await b.source.read(maskRel)
          r.status = 'skipped'
          r.info = 'mask exists'
          counts.skipped++
          if (lead) await app.setLast(file, maskBytes)
        } else {
          if (deskull) {
            r.info = 'deskulling…'
            updateRow(idx)
            phase = [0, 0.1]
            ct = (await app.deskull(file)).file
            r.deskulled = true
            if (saveDeskulled && writes) {
              const ctRel = `${stripImageExtension(r.rel)}${DESKULLED}.nii.gz`
              if (b.source.exists(ctRel)) app.log(`${ctRel} already exists; not overwritten.`)
              else await output(ctRel, await gzip(new Uint8Array(await ct.arrayBuffer())))
            }
            r.info = 'segmenting…'
            updateRow(idx)
            phase = [0.1, 1]
          }
          result = await app.segment(ct, folds, file.name)
          maskBytes = result.maskNifti
          result.maskName = maskName
          await output(maskRel, maskBytes)
          const s = result.stats
          r.status = 'done'
          r.info = `${(s.mask_mm3 / 1000).toFixed(2)} cm³`
          r.stats = s
          counts.segmented++
        }
        let leadMsg = null
        if (lead) {
          leadMsg = await app.fitLead(lead.type, lead.diameter)
          leadMsg.leadName = leadModelNameForMask(maskName)
          await output(dirOf(r.rel) + leadMsg.leadName, leadMsg.leadNifti)
          r.info += ` · ${leadMsg.leads.length} lead${leadMsg.leads.length === 1 ? '' : 's'}`
          r.leads = leadMsg.leads.length
        }
        r.seconds = (performance.now() - ts) / 1000
        if (r.status === 'done') r.info += ` · ${r.seconds.toFixed(0)}s`
        r.item = { file, maskBytes, maskName, result, lead: leadMsg }
        app.log(`[${i + 1}/${n}] ${r.rel}: ${r.status}, ${r.info}`)
        await app.showItem({ ...r.item, file: ct }, { keepBusy: true }) // r.item keeps the CT on disk, not the copy in memory
      } catch (e) {
        r.status = 'failed'
        r.error = String(e?.message || e)
        r.info = 'failed'
        counts.failed++
        app.log(`[${i + 1}/${n}] ${r.rel}: FAILED ${r.error}`)
      }
      updateRow(idx)
    }
    offProgress()
    const notRun = rows.filter((r) => r.status === 'pending')
    for (const r of notRun) r.status = 'stopped'
    const mins = ((performance.now() - t0) / 60000).toFixed(1)
    b.summary = `${b.stop ? 'Stopped' : 'Done'} in ${mins} min: ${counts.segmented} segmented, ${counts.skipped} skipped, ${counts.failed} failed` +
      (notRun.length ? `, ${notRun.length} not run` : '') + '.'
    app.log(b.summary)
    b.running = false
    b.stop = false
    app.setBusy(false)
    render()
    if (b.zip.length) downloadZip()
    if (counts.failed) {
      app.showDialog('Batch finished with errors', `<p>${esc(b.summary)}</p><p>Failed:</p><ul>${rows.filter((r) => r.status === 'failed').map((r) => `<li><b>${esc(r.rel)}</b>: ${esc(r.error)}</li>`).join('')}</ul>`)
    }
  }

  function downloadZip() {
    if (!b.zip.length) return
    app.download(makeZip(b.zip), `${b.source.name}_segmentations.zip`, 'application/zip')
  }

  function downloadCsv() {
    const q = (v) => `"${String(v ?? '').replace(/"/g, '""')}"`
    const lines = [['ct', 'status', 'deskulled', 'mask_voxels', 'mask_cm3', 'lead_model', 'lead_diameter_mm', 'leads', 'seconds', 'error'].join(',')]
    for (const r of b.rows.filter((x) => x.status !== 'pending' && x.status !== 'unsupported')) {
      lines.push([q(r.rel), r.status, r.deskulled ? 'yes' : 'no', r.stats?.mask_voxels ?? '', r.stats ? (r.stats.mask_mm3 / 1000).toFixed(3) : '',
        q(r.leadUsed?.type ?? ''), r.leadUsed?.diameter.toFixed(2) ?? '', r.leads ?? '', r.seconds?.toFixed(1) ?? '', q(r.error)].join(','))
    }
    app.download(new TextEncoder().encode(lines.join('\n') + '\n'), `${b.source.name}_batch_summary.csv`, 'text/csv')
  }

  return { pickFolder, open, isRunning: () => b.running, refresh: () => b.source && !b.running && render() }
}
