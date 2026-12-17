// The segmentation pipeline, shared by the browser worker (worker.js) and the command line (tools/leadseg.mjs):
// deskull (MindGrab) → read CT → preprocess → ONNX inference → post-processing → mask NIfTI, and the lead model.
//
// It has no browser or Node dependencies of its own: the caller passes a `runtime` with
//   ort                                   onnxruntime (web or node)
//   createSession(bytes, backend)         → InferenceSession
//   loadModelBytes(file, entry, onProgress(fraction, cached)) → ArrayBuffer
//   manifest                              models/manifest.json
//   chooseBackend(settings)               → { backend, label }   (label: shown in the log)
//   gpu                                   a WebGPU GPU object (navigator.gpu), or null: MindGrab then runs on the CPU
//   mindgrab(ctBytes)                     optional: another MindGrab (e.g. the native CUDA build) → { mask (NIfTI bytes), backend }
//   progress(stage, fraction, message), log(message)
import { DEFAULT_SETTINGS, MODEL_INPUT_TRANSPOSED, SEGMENTATION_SUFFIX } from '../pipeline/constants.js'
import { ijkToRas3x3, leadModelFileName, maskFileName, readNifti, tipAtMaxK, writeMaskNifti } from '../pipeline/nifti.js'
import { describeLeads, fitLeadCenterlines, rasterizeLeadModel } from '../pipeline/leadmodel.js'
import { applyBrainMask } from '../pipeline/deskull.js'
import { metalSlices, preprocessSliceWindowInto, untransposeTileInto } from '../pipeline/preprocess.js'
import { CROP_MAX_PASSES, CROP_METAL_HU, growBox, initialBox, leadMetalExtent } from '../pipeline/crop.js'
import { classifyProbabilities, postprocess } from '../pipeline/postprocess.js'
import { lasReorder } from '../pipeline/orient.js'

const now = () => performance.now()
const secs = (ms) => (ms / 1000).toFixed(2)

/** A brain mask smaller than this means MindGrab found no brain. */
const MIN_BRAIN_CM3 = 300

export class Engine {
  constructor(runtime) {
    this.rt = runtime
    this.last = null // the last CT + mask, so the lead model can be (re)fitted without re-running the network
    this.cachedSession = null // one model session is kept (an ensemble swaps folds), bounding GPU memory
  }

  progress(stage, p, message) {
    this.rt.progress?.(stage, p, message)
  }

  log(message) {
    this.rt.log?.(message)
  }

  async releaseSession() {
    const s = this.cachedSession
    this.cachedSession = null
    if (s) await s.session.release().catch(() => {})
  }

  /** Remove everything outside the brain with Brainchop's MindGrab. Returns { ct: Uint8Array (.nii), cm3, ms, backend }. */
  async deskull(file) {
    const t = now()
    this.progress('deskull', 0.02, 'Removing the skull…')
    const ct = new Uint8Array(file)
    // Deskulling may use fp16 (only the lead segmentation must be fp32): MindGrab's own default on the GPU (fp16 where
    // the GPU supports it), its CPU build without a GPU, or another MindGrab the runtime provides (native CUDA).
    let res = null
    if (this.rt.mindgrab) {
      try {
        res = await this.rt.mindgrab(ct)
      } catch (e) {
        this.log(`Native MindGrab failed (${e.message}); using the built-in MindGrab from now on.`)
        this.rt.mindgrab = null
      }
    }
    if (!res) {
      const { segment } = await import('@brainchop/core/mindgrab')
      res = await segment(ct.slice(), {
        model: 'mindgrab',
        ct: true, // Hounsfield input
        mask: true,
        gzipOutput: false,
        backend: this.rt.gpu ? 'webgpu' : 'cpu',
        onProgress: (p) => this.progress('deskull', 0.02 + 0.85 * p.progress, 'Removing the skull…'),
      })
    }
    const brain = await readNifti(res.mask)
    const px = brain.header.pixdim
    let voxels = 0
    for (let p = 0; p < brain.data.length; p++) voxels += brain.data[p] > 0 ? 1 : 0
    const cm3 = (voxels * Math.abs(px[1] * px[2] * px[3])) / 1000
    if (cm3 < MIN_BRAIN_CM3) throw new Error(`No brain was found in this image (only ${cm3.toFixed(0)} cm³).`)
    const out = await applyBrainMask(ct, brain.data)
    const ms = Math.round(now() - t)
    this.log(`Deskull (Brainchop MindGrab, ${res.backend}): kept ${cm3.toFixed(0)} cm³ in ${secs(ms)}s.`)
    return { ct: out, cm3, ms, backend: res.backend }
  }

  /** Use an existing segmentation of a CT (both NIfTI bytes) for the lead model. Throws if they don't belong together. */
  async setLast(file, maskFile, name) {
    const ct = await readNifti(file)
    const m = await readNifti(maskFile)
    if (m.nx !== ct.nx || m.ny !== ct.ny || m.nz !== ct.nz) throw new Error(`Mask ${m.nx}×${m.ny}×${m.nz} and CT ${ct.nx}×${ct.ny}×${ct.nz} are on different grids.`)
    const ctAxes = ijkToRas3x3(ct.header).flat()
    if (ijkToRas3x3(m.header).some((row, r) => row.some((v, c) => Math.abs(v - ctAxes[3 * r + c]) > 0.01))) throw new Error('The mask and CT have different orientations or voxel sizes.')
    if (m.header.sformCode > 0 && ct.header.sformCode > 0 && m.header.srow.some((row, r) => Math.abs(row[3] - ct.header.srow[r][3]) > 0.5)) throw new Error('The mask and CT are at different positions in space.')
    const mask = Uint8Array.from(m.data, (v) => (v > 0 ? 1 : 0))
    const voxels = mask.reduce((s, v) => s + v, 0)
    if (voxels > 0.02 * mask.length) throw new Error('This does not look like a lead segmentation: too much of it is filled in.')
    this.last = { ct, mask, name }
  }

  /** Fit the true-size lead model on the last mask. Returns { leadNifti (.nii.gz), leadName, leads, voxels, leadType, diameter, ms }. */
  async leadModel(leadType, diameter) {
    if (!this.last) throw new Error('Run a segmentation first.')
    const { ct, mask, name } = this.last
    const t = now()
    // fitted in LAS order (axial slices), like the segmentation; the tube is put back in the CT's stored order
    const re = lasReorder(ct)
    const g = re ? { nx: re.nx, ny: re.ny, nz: re.nz, header: re.header, data: re.toLas(ct.data), mask: re.toLas(mask) }
      : { nx: ct.nx, ny: ct.ny, nz: ct.nz, header: ct.header, data: ct.data, mask }
    const dims = [g.nz, g.ny, g.nx]
    const spacing = [g.header.pixdim[3], g.header.pixdim[2], g.header.pixdim[1]].map(Math.abs)
    const leads = fitLeadCenterlines(g.mask, g.data, dims, spacing, { tipAtMaxK: tipAtMaxK(g.header) })
    const tube = re ? re.toStored(rasterizeLeadModel(dims, spacing, leads, diameter)) : rasterizeLeadModel(dims, spacing, leads, diameter)
    let voxels = 0
    for (let p = 0; p < tube.length; p++) voxels += tube[p]
    const info = describeLeads(leads)
    info.forEach((l, n) => this.log(`Lead model ${n + 1}: ${l.n_slices} slices, centre-line scatter ${l.rms_mm.toFixed(2)} mm, ` +
      `length ${l.length_mm.toFixed(1)} mm, tip where CT falls half-way (${l.metal_hu.toFixed(0)} → ${l.brain_hu.toFixed(0)} HU).`))
    this.log(`Lead model: ${leads.length} lead(s), ${leadType}, ${diameter.toFixed(2)} mm diameter, ${voxels} voxels (${secs(now() - t)}s).`)
    const leadNifti = await writeMaskNifti(ct.header, tube)
    return { leadNifti, leadName: leadModelFileName(name), leads: info, voxels, leadType, diameter, ms: Math.round(now() - t) }
  }

  /** Load (or reuse) the session for one fold. */
  async getSession(fold, fi, { folds, backend, timings }) {
    const { manifest } = this.rt
    const file = `fold${fold}.fp32.onnx` // fp32 only: half precision changes the mask
    const entry = manifest.models[file]
    if (!entry) throw new Error(`Model ${file} is missing from models/manifest.json.`)
    const t = now()
    const label = folds.length > 1 ? `model ${fi + 1}/${folds.length}` : 'model'
    const key = `${file}|${backend}|${entry.sha256}`
    if (this.cachedSession?.key !== key) {
      await this.releaseSession()
      const bytes = await this.rt.loadModelBytes(file, entry, (f, cached) =>
        this.progress('model', 0.03 + 0.07 * f, cached ? `Loading ${label} (cached)…` : `Downloading ${label} ${(f * entry.bytes / 2 ** 20).toFixed(0)}/${(entry.bytes / 2 ** 20).toFixed(0)} MB…`))
      this.progress('model', 0.1, `Preparing ${label}…`)
      this.cachedSession = { key, session: await this.rt.createSession(bytes, backend) }
      this.log(`Fold ${fold} ready (${(entry.bytes / 2 ** 20).toFixed(0)} MB, ${secs(now() - t)}s).`)
    }
    timings.modelLoad += now() - t
    return this.cachedSession.session
  }

  /**
   * Mean sigmoid probability over the folds for a region { slices, j0, j1, i0, i1 } (half-open window, the same
   * for every slice). Returns Float32Array in stack layout: [slice k][j - j0][i - i0]. Each slice is z-scored on
   * the whole slice and shown to the model transposed (MODEL_INPUT_TRANSPOSED).
   */
  async inferRegion({ slices, j0, j1, i0, i1 }, ctx, passLabel) {
    if (!MODEL_INPUT_TRANSPOSED) throw new Error('Only transposed model input is implemented.')
    const { ort } = this.rt
    const { vol, nx, ny, folds, settings, timings, prof } = ctx
    const TJ = j1 - j0
    const TI = i1 - i0
    const tileN = TJ * TI
    const ensemble = folds.length > 1
    const out = new Float32Array(slices.length * tileN)
    const bs = Math.max(1, settings.batchSize | 0)
    const input = new Float32Array(bs * tileN)
    const tmp = new Float32Array(bs * tileN)
    const total = folds.length * slices.length
    let done = 0
    for (const [fi, fold] of folds.entries()) {
      const session = await this.getSession(fold, fi, ctx)
      const t = now()
      try {
        for (let s = 0; s < slices.length; s += bs) {
          const b = Math.min(bs, slices.length - s)
          let tp = now()
          for (let k = 0; k < b; k++) preprocessSliceWindowInto(vol, nx, ny, slices[s + k], i0, i1, j0, j1, input, k * tileN)
          prof.prep += now() - tp
          tp = now()
          const tensor = new ort.Tensor('float32', input.subarray(0, b * tileN), [b, 1, TI, TJ])
          const res = await session.run({ input: tensor })
          const logits = res.logits.data
          prof.run += now() - tp
          tp = now()
          for (let k = 0; k < b; k++) untransposeTileInto(logits, k * tileN, TI, TJ, tmp, k * tileN)
          tensor.dispose?.()
          res.logits.dispose?.()
          const off = s * tileN
          for (let p = 0; p < b * tileN; p++) {
            const sig = 1 / (1 + Math.exp(-tmp[p]))
            if (ensemble) out[off + p] += Math.fround(sig)
            else out[off + p] = sig
          }
          prof.post += now() - tp
          done += b
          this.progress('inference', 0.1 + 0.8 * (done / total),
            `Segmenting${ensemble ? ` (fold ${fi + 1}/${folds.length})` : ''}${passLabel} ${s + b}/${slices.length} slices…`)
        }
      } catch (e) {
        await this.releaseSession() // don't reuse a session that failed mid-run
        throw e
      }
      timings.inference += now() - t
      this.log(`Fold ${fold}${passLabel}: ${slices.length} slices of ${TI}×${TJ} in ${secs(now() - t)}s (${((now() - t) / Math.max(1, slices.length)).toFixed(0)} ms/slice).`)
    }
    if (ensemble) for (let p = 0; p < out.length; p++) out[p] /= folds.length
    return out
  }

  /**
   * Segment the leads in a CT (NIfTI bytes). Returns { maskNifti (.nii.gz), maskName, mask, stats, timings, backend,
   * folds }, and keeps the CT + mask for leadModel().
   */
  async segment(file, name, folds, userSettings = {}) {
    const settings = { ...DEFAULT_SETTINGS, ...userSettings }
    const timings = {}
    const t0 = now()
    const log = (m) => this.log(m)

    // 1. Read the CT.
    this.progress('read', 0.01, 'Reading CT…')
    let t = now()
    const ct = await readNifti(file)
    timings.read = now() - t
    const sp0 = ct.header.pixdim
    log(`CT ${ct.nx}×${ct.ny}×${ct.nz}, spacing ${sp0[1].toFixed(3)}×${sp0[2].toFixed(3)}×${sp0[3].toFixed(3)} mm (${secs(timings.read)}s).`)
    // A CT stored in another orientation (e.g. sagittally) is reordered to LAS, the axial orientation the model was
    // trained on: only the voxel order changes (no interpolation). The mask is put back in the stored order at the end.
    const re = lasReorder(ct)
    const { nx, ny, nz } = re ?? ct
    const vol = re ? re.toLas(ct.data) : ct.data
    const sp = re ? re.header.pixdim : sp0
    if (re) log(`CT stored as ${re.from}: reordered to LAS (axial) for segmentation, ${nx}×${ny}×${nz}; results are put back in the stored order.`)

    // 2. Backend.
    const { backend, label } = await this.rt.chooseBackend(settings)
    log(`Backend: ${label}.`)

    // 3–4. Inference. Fold-outer, so only one model is on the GPU at a time.
    const sliceN = nx * ny
    const classes = new Uint8Array(sliceN * nz)
    timings.modelLoad = 0
    timings.inference = 0
    const prof = { prep: 0, run: 0, post: 0 } // per-step totals inside the inference loop (ms)
    const ctx = { vol, nx, ny, folds, backend, settings, timings, prof }
    const lowF = Math.fround(settings.holeFillLow)
    const fullRegion = () => {
      const keep = settings.skipMetalFree ? metalSlices(vol, nx, ny, nz, settings.metalSkipHu) : new Uint8Array(nz).fill(1)
      const slices = []
      for (let z = 0; z < nz; z++) if (keep[z]) slices.push(z)
      log(settings.skipMetalFree
        ? `Slices with metal (≥ ${settings.metalSkipHu} HU ± 2): ${slices.length}/${nz}; the rest are skipped.`
        : `Running all ${nz} slices.`)
      return { slices, j0: 0, j1: ny, i0: 0, i1: nx }
    }
    let region = null
    let prob
    const ext = settings.cropToLeads ? leadMetalExtent(vol, nz, ny, nx) : null
    if (settings.cropToLeads && !ext) log(`Fast mode: no metal ≥ ${CROP_METAL_HU} HU found; running full slices.`)
    if (ext) {
      // Fast mode: a box around the leads, grown and re-run while the predicted lead touches its faces.
      let box = initialBox(ext, nz, ny, nx)
      for (let pass = 1; ; pass++) {
        region = { slices: Array.from({ length: box.z1 - box.z0 }, (_, k) => box.z0 + k), j0: box.j0, j1: box.j1, i0: box.i0, i1: box.i1 }
        const frac = (region.slices.length * (box.j1 - box.j0) * (box.i1 - box.i0)) / (nz * sliceN)
        log(`Fast mode pass ${pass}: slices ${box.z0}–${box.z1 - 1}, ${box.i1 - box.i0}×${box.j1 - box.j0} px (${(100 * frac).toFixed(0)}% of the volume).`)
        prob = await this.inferRegion(region, ctx, pass > 1 ? ` (pass ${pass})` : '')
        const hit = new Uint8Array(prob.length)
        for (let p = 0; p < prob.length; p++) hit[p] = prob[p] > lowF ? 1 : 0
        const grown = growBox(box, hit, nz, ny, nx)
        if (!grown) break
        if (pass >= CROP_MAX_PASSES) {
          // Never cut a lead off: the box still touches it after the last pass, so run whole slices instead.
          log(`Fast mode: the lead still reaches the edge of the box after ${pass} passes; running full slices instead.`)
          region = null
          break
        }
        log('Fast mode: the lead reaches the edge of the box; growing it.')
        box = grown
      }
    }
    if (!region) {
      region = fullRegion()
      prob = await this.inferRegion(region, ctx, '')
    }
    // Classify the region's probabilities into the class volume (2 = mask, 1 = hole-fill candidate).
    const TJ = region.j1 - region.j0
    const TI = region.i1 - region.i0
    for (const [k, z] of region.slices.entries()) {
      for (let jj = 0; jj < TJ; jj++) {
        const src = prob.subarray((k * TJ + jj) * TI, (k * TJ + jj + 1) * TI)
        classifyProbabilities(src, settings.threshold, settings.holeFillLow, classes, z * sliceN + (region.j0 + jj) * nx + region.i0)
      }
    }
    log(`Inference breakdown: preprocess ${secs(prof.prep)}s, ORT run ${secs(prof.run)}s, sigmoid/threshold ${secs(prof.post)}s.`)
    Object.assign(timings, { slicePrep: prof.prep, ortRun: prof.run, slicePost: prof.post })

    // 5. 3D post-processing (stack layout: n = nz, h = ny, w = nx).
    this.progress('postprocess', 0.92, 'Post-processing…')
    t = now()
    const spacing = [Math.abs(sp[3]), Math.abs(sp[2]), Math.abs(sp[1])] // (dk, dj, di) mm
    const { mask, stats } = postprocess(classes, nz, ny, nx, vol, settings, spacing)
    timings.postprocess = now() - t
    log(`Threshold > ${settings.threshold}: ${stats.threshold_voxels} voxels.`)
    if (settings.holeFill) log(`Hole fill (> ${settings.holeFillLow} or ≥ ${settings.gapFillMinHu} HU): +${stats.hole_fill_added_voxels} voxels in ${stats.hole_fill_slices.length} slice(s).`)
    if (settings.gapFill) log(`Gap fill (tolerance ${settings.gapFillTolerance} px): +${stats.gap_fill_added_voxels} voxels in ${stats.gap_fill_slices.length} slice(s).`)

    // 6. Mask NIfTI with the CT's geometry.
    this.progress('write', 0.97, 'Writing mask…')
    t = now()
    this.last = null
    const stored = re ? re.toStored(mask) : mask // the CT's own voxel order, for the file, the viewer and the lead model
    const maskNifti = await writeMaskNifti(ct.header, stored)
    timings.write = now() - t
    timings.total = now() - t0
    stats.mask_mm3 = stats.mask_voxels * Math.abs(sp[1] * sp[2] * sp[3])
    stats.slices_total = nz
    stats.slices_run = region.slices.length
    log(`Done: ${stats.mask_voxels} voxels (${(stats.mask_mm3 / 1000).toFixed(2)} cm³) in ${secs(timings.total)}s.`)
    this.last = { ct, mask: stored, name }
    this.progress('done', 1, 'Done')
    return {
      maskNifti,
      maskName: maskFileName(name, SEGMENTATION_SUFFIX),
      mask: stored,
      stats,
      timings: Object.fromEntries(Object.entries(timings).map(([k, v]) => [k, Math.round(v)])),
      backend,
      folds,
    }
  }
}
