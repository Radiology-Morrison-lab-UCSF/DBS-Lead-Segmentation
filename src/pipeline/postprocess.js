// Port of the 3D post-processing in tools/python/reference.py:
//   fill_lead_holes, fill_single_slice_gaps, postprocess_probability_stack.
//
// Everything works on a (n, h, w) stack stored flat in C order (index = z*h*w + y*w + x), which is NIfTI file
// order with n = nz, h = ny, w = nx.
//
// Instead of a float probability volume, inference produces a Uint8 "class" volume:
//   2 = prob > threshold (the mask), 1 = prob > hole-fill low threshold (hole-fill candidate), 0 = otherwise.
// Probabilities are float32 and the thresholds are compared as float32 (Math.fround), as numpy does.

import { HOLE_MAX_GAP_MM, HOLE_MIN_SLICES, HOLE_NEIGHBOURS, HOLE_RADIUS_MM, HOLE_WEAK_FRACTION } from './constants.js'

/** Classify float32 probabilities (any typed array) into the class volume, in place into `out`. */
export function classifyProbabilities(prob, threshold, low, out, outOffset = 0) {
  const hi = Math.fround(threshold)
  const lo = Math.fround(low)
  for (let p = 0; p < prob.length; p++) {
    const v = prob[p] > 1 ? 1 : prob[p] // clip to [0, 1] (values below 0 can't pass either threshold)
    out[outOffset + p] = v > hi ? 2 : v > lo ? 1 : 0
  }
}

/** Square (Chebyshev) dilation of a 2D slice by radius r; returns a new Uint8Array. */
function dilate2d(src, h, w, r) {
  if (r <= 0) return src.slice()
  // Separable max filter: rows then columns, border treated as 0 (scipy binary_dilation default).
  const tmp = new Uint8Array(h * w)
  for (let y = 0; y < h; y++) {
    const row = y * w
    for (let x = 0; x < w; x++) {
      if (!src[row + x]) continue
      const x0 = Math.max(0, x - r)
      const x1 = Math.min(w - 1, x + r)
      for (let k = x0; k <= x1; k++) tmp[row + k] = 1
    }
  }
  const out = new Uint8Array(h * w)
  for (let y = 0; y < h; y++) {
    const row = y * w
    for (let x = 0; x < w; x++) {
      if (!tmp[row + x]) continue
      const y0 = Math.max(0, y - r)
      const y1 = Math.min(h - 1, y + r)
      for (let k = y0; k <= y1; k++) out[k * w + x] = 1
    }
  }
  return out
}

/** 8-connected labelling of a 2D binary slice. Returns { labels: Int32Array, count, pixels: Int32Array[] }. */
function label2d(src, h, w) {
  const labels = new Int32Array(h * w)
  const pixels = []
  const queue = new Int32Array(h * w)
  let count = 0
  for (let s = 0; s < h * w; s++) {
    if (!src[s] || labels[s]) continue
    count++
    labels[s] = count
    let head = 0
    let tail = 0
    queue[tail++] = s
    while (head < tail) {
      const p = queue[head++]
      const y = (p / w) | 0
      const x = p - y * w
      for (let dy = -1; dy <= 1; dy++) {
        const yy = y + dy
        if (yy < 0 || yy >= h) continue
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx
          if (xx < 0 || xx >= w) continue
          const q = yy * w + xx
          if (src[q] && !labels[q]) {
            labels[q] = count
            queue[tail++] = q
          }
        }
      }
    }
    pixels.push(queue.slice(0, tail))
  }
  return { labels, count, pixels }
}

/** Pixels within Chebyshev distance r of the given pixel list (r = 0: the pixels themselves). */
function forEachInRadius(pix, h, w, r, fn) {
  if (r <= 0) {
    for (const p of pix) fn(p)
    return
  }
  const seen = new Set()
  for (const p of pix) {
    const y = (p / w) | 0
    const x = p - y * w
    for (let yy = Math.max(0, y - r); yy <= Math.min(h - 1, y + r); yy++) {
      for (let xx = Math.max(0, x - r); xx <= Math.min(w - 1, x + r); xx++) {
        const q = yy * w + xx
        if (!seen.has(q)) {
          seen.add(q)
          fn(q)
        }
      }
    }
  }
}

/**
 * Fill a lead missing on one isolated slice when present directly above and below (fill_single_slice_gaps).
 * `mask` (Uint8Array, n*h*w) is not modified. `allowed` (Uint8Array or null) restricts filled voxels.
 * Returns { mask, added, slices }.
 */
export function fillSingleSliceGaps(mask, n, h, w, gapTol = 1, allowed = null) {
  const out = mask.slice()
  const slices = []
  if (n < 3) return { mask: out, added: 0, slices }
  gapTol = Math.max(0, gapTol | 0)
  const matchRadius = gapTol
  const absentRadius = Math.max(gapTol, 1)
  const hw = h * w
  const sliceOf = (z) => mask.subarray(z * hw, (z + 1) * hw)

  // Dilated slices, computed lazily and cached (each is needed for z-1 and z+1).
  const dilCache = new Map()
  const dilated = (z) => {
    if (!dilCache.has(z)) dilCache.set(z, gapTol > 0 ? dilate2d(sliceOf(z), h, w, gapTol) : sliceOf(z))
    if (dilCache.size > 4) dilCache.delete(dilCache.keys().next().value)
    return dilCache.get(z)
  }
  // Quick skip: slices whose neighbours are both empty can't have candidates.
  const nonEmpty = new Uint8Array(n)
  for (let z = 0; z < n; z++) {
    const s = sliceOf(z)
    for (let p = 0; p < hw; p++) {
      if (s[p]) {
        nonEmpty[z] = 1
        break
      }
    }
  }

  let addedTotal = 0
  const cand = new Uint8Array(hw)
  for (let z = 1; z < n - 1; z++) {
    if (!nonEmpty[z - 1] || !nonEmpty[z + 1]) continue
    const dBelow = dilated(z - 1)
    const dAbove = dilated(z + 1)
    const mz = sliceOf(z)
    let any = false
    for (let p = 0; p < hw; p++) {
      const c = dBelow[p] && dAbove[p] && !mz[p] ? 1 : 0
      cand[p] = c
      if (c) any = true
    }
    if (!any) continue
    const regions = label2d(cand, h, w)
    const below = label2d(sliceOf(z - 1), h, w).labels
    const above = label2d(sliceOf(z + 1), h, w).labels
    const add = []
    for (let r = 0; r < regions.count; r++) {
      const pix = regions.pixels[r]
      let present = false
      forEachInRadius(pix, h, w, absentRadius, (q) => {
        if (mz[q]) present = true
      })
      if (present) continue // lead (partly) present on this slice: not a missing-slice gap
      const idsBelow = new Set()
      const idsAbove = new Set()
      forEachInRadius(pix, h, w, matchRadius, (q) => {
        if (below[q]) idsBelow.add(below[q])
        if (above[q]) idsAbove.add(above[q])
      })
      if (idsBelow.size !== 1 || idsAbove.size !== 1) continue // ambiguous: would merge two leads
      for (const p of pix) {
        if (allowed && !allowed[z * hw + p]) continue
        add.push(p)
      }
    }
    if (add.length) {
      let added = 0
      for (const p of add) {
        if (!out[z * hw + p]) {
          out[z * hw + p] = 1
          added++
        }
      }
      addedTotal += added
      slices.push(z)
    }
  }
  return { mask: out, added: addedTotal, slices }
}

// ---------------------------------------------------------------- hole fill (fill_lead_holes)

/**
 * 26-connected labelling of the mask voxels, numbered in raster order (as scipy.ndimage.label). Works on the list of
 * set voxels only, so memory stays small however far apart they are. Returns null for an empty mask, else
 * { count, zMin, zMax, perSlice } where perSlice[label] maps z → [voxels, Σj, Σi].
 */
function labelPieces(mask, n, h, w) {
  const hw = h * w
  let count = 0
  for (let p = 0; p < mask.length; p++) if (mask[p]) count++
  if (!count) return null
  const voxels = new Float64Array(count) // flat indices, ascending (Float64: exact beyond 2^31 voxels)
  for (let p = 0, k = 0; p < mask.length; p++) if (mask[p]) voxels[k++] = p
  const find = (q) => {
    let lo = 0, hi = count - 1
    while (lo <= hi) {
      const mid = (lo + hi) >> 1
      if (voxels[mid] < q) lo = mid + 1
      else if (voxels[mid] > q) hi = mid - 1
      else return mid
    }
    return -1
  }
  const labels = new Int32Array(count)
  const queue = new Int32Array(count)
  const zMin = [0], zMax = [0], perSlice = [null]
  let pieces = 0
  for (let s = 0; s < count; s++) {
    if (labels[s]) continue
    const c = ++pieces
    labels[s] = c
    const slices = new Map()
    let lo = n, hi = -1
    let head = 0, tail = 0
    queue[tail++] = s
    while (head < tail) {
      const p = voxels[queue[head++]]
      const z = Math.floor(p / hw)
      const y = Math.floor((p - z * hw) / w)
      const x = p - z * hw - y * w
      let e = slices.get(z)
      if (!e) slices.set(z, (e = [0, 0, 0]))
      e[0]++
      e[1] += y
      e[2] += x
      if (z < lo) lo = z
      if (z > hi) hi = z
      for (let dz = -1; dz <= 1; dz++) {
        const zz = z + dz
        if (zz < 0 || zz >= n) continue
        for (let dy = -1; dy <= 1; dy++) {
          const yy = y + dy
          if (yy < 0 || yy >= h) continue
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx
            if (xx < 0 || xx >= w) continue
            const q = zz * hw + yy * w + xx
            if (!mask[q]) continue
            const k = find(q)
            if (!labels[k]) {
              labels[k] = c
              queue[tail++] = k
            }
          }
        }
      }
    }
    zMin.push(lo)
    zMax.push(hi)
    perSlice.push(slices)
  }
  return { count: pieces, zMin, zMax, perSlice }
}

/** Root label of each piece after joining pieces of one lead split by a short gap (_link_lead_pieces). */
function linkPieces(pieces, dk, dj, di, maxGapMm) {
  const n = pieces.count
  const centroid = (c, z) => {
    const e = pieces.perSlice[c].get(z)
    return [e[1] / e[0], e[2] / e[0]]
  }
  const top = [null], bottom = [null] // centroids at the piece's first (zMin) and last (zMax) slice
  for (let c = 1; c <= n; c++) {
    top.push(centroid(c, pieces.zMin[c]))
    bottom.push(centroid(c, pieces.zMax[c]))
  }
  const pairs = []
  for (let a = 1; a <= n; a++) {
    for (let b = 1; b <= n; b++) {
      const missing = pieces.zMin[b] - pieces.zMax[a] - 1
      if (a === b || missing < 0 || !(missing <= 1 || missing * dk <= maxGapMm)) continue
      const dy = (bottom[a][0] - top[b][0]) * dj
      const dx = (bottom[a][1] - top[b][1]) * di
      const apart = Math.sqrt(dy * dy + dx * dx)
      if (apart <= 2.0 + (missing + 1) * dk) pairs.push([missing, apart, a, b]) // leads tilt by less than ~45°
    }
  }
  pairs.sort((p, q) => p[0] - q[0] || p[1] - q[1] || p[2] - q[2] || p[3] - q[3])
  const parent = Array.from({ length: n + 1 }, (_, i) => i)
  const find = (x) => {
    while (parent[x] !== x) x = parent[x]
    return x
  }
  const usedTop = new Set(), usedBottom = new Set()
  for (const [, , a, b] of pairs) {
    if (usedTop.has(a) || usedBottom.has(b)) continue
    usedTop.add(a)
    usedBottom.add(b)
    parent[find(b)] = find(a)
  }
  return parent.map((_, x) => find(x))
}

function median(values) {
  const v = values.slice().sort((a, b) => a - b)
  const m = v.length >> 1
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2
}

/**
 * Fill slices where a lead is missing or much too small, between good slices of the same lead (fill_lead_holes).
 * `mask` (Uint8Array, n*h*w) is not modified. Candidates are class >= 1 voxels (prob > low threshold) or CT >= minHu.
 * `spacing` is [dk, dj, di] in mm. Returns { mask, added, slices }.
 */
export function fillLeadHoles(mask, classes, ct, n, h, w, spacing, minHu = 1500, opts = {}) {
  const maxGapMm = opts.maxGapMm ?? HOLE_MAX_GAP_MM
  const weak = opts.weak ?? HOLE_WEAK_FRACTION
  const radius = opts.radiusMm ?? HOLE_RADIUS_MM
  const [dk, dj, di] = spacing.map((v) => Math.abs(v))
  const out = mask.slice()
  const pieces = labelPieces(mask, n, h, w)
  if (!pieces) return { mask: out, added: 0, slices: [] }
  const root = linkPieces(pieces, dk, dj, di, maxGapMm)
  // Per lead (root label): voxels, Σj and Σi on each slice.
  const leads = new Map()
  for (let c = 1; c <= pieces.count; c++) {
    const r = root[c]
    if (!leads.has(r)) leads.set(r, { area: new Float64Array(n), sj: new Float64Array(n), si: new Float64Array(n) })
    const L = leads.get(r)
    for (const [z, e] of pieces.perSlice[c]) {
      L.area[z] += e[0]
      L.sj[z] += e[1]
      L.si[z] += e[2]
    }
  }
  const hw = h * w
  const r2 = radius * radius
  let added = 0
  const filled = new Set()
  for (const r of [...leads.keys()].sort((a, b) => a - b)) {
    const { area, sj, si } = leads.get(r)
    const present = []
    for (let z = 0; z < n; z++) if (area[z]) present.push(z)
    if (present.length < HOLE_MIN_SLICES) continue
    const good = []
    for (let z = present[0]; z <= present[present.length - 1]; z++) {
      if (!area[z]) continue
      const near = []
      for (let q = Math.max(0, z - HOLE_NEIGHBOURS); q < Math.min(n, z + HOLE_NEIGHBOURS + 1); q++) if (area[q]) near.push(area[q])
      if (area[z] >= weak * median(near)) good.push(z)
    }
    for (let g = 0; g + 1 < good.length; g++) {
      const za = good[g], zb = good[g + 1]
      const missing = zb - za - 1
      if (missing < 1 || !(missing === 1 || missing * dk <= maxGapMm)) continue
      const ca = [sj[za] / area[za], si[za] / area[za]]
      const cb = [sj[zb] / area[zb], si[zb] / area[zb]]
      for (let z = za + 1; z < zb; z++) {
        const t = (z - za) / (zb - za)
        const cj = (1 - t) * ca[0] + t * cb[0]
        const ci = (1 - t) * ca[1] + t * cb[1]
        const want = Math.floor((1 - t) * area[za] + t * area[zb] + 0.5) - area[z]
        if (want <= 0) continue
        const base = z * hw
        const cand = []
        const j0 = Math.max(0, Math.ceil(cj - radius / dj) - 1), j1 = Math.min(h - 1, Math.floor(cj + radius / dj) + 1)
        const i0 = Math.max(0, Math.ceil(ci - radius / di) - 1), i1 = Math.min(w - 1, Math.floor(ci + radius / di) + 1)
        for (let j = j0; j <= j1; j++) {
          const ddj = (j - cj) * dj
          for (let i = i0; i <= i1; i++) {
            const ddi = (i - ci) * di
            const p = j * w + i
            if (ddj * ddj + ddi * ddi <= r2 && !out[base + p] && (classes[base + p] >= 1 || ct[base + p] >= minHu)) cand.push(p)
          }
        }
        if (!cand.length) continue
        // Candidates first, then brightest, then raster order.
        cand.sort((p, q) => (classes[base + q] >= 1) - (classes[base + p] >= 1) || ct[base + q] - ct[base + p] || p - q)
        const take = Math.min(want, cand.length)
        for (let k = 0; k < take; k++) out[base + cand[k]] = 1
        added += take
        filled.add(z)
      }
    }
  }
  return { mask: out, added, slices: [...filled].sort((a, b) => a - b) }
}

/**
 * Threshold → optional hole fill → optional gap fill, as postprocess_probability_stack.
 * `classes` is the class volume (see classifyProbabilities). `rawVol` is the raw CT in the same layout, used by hole
 * fill and by the gap-fill HU gate (settings.gapFillHuCheck). `spacing` = [dk, dj, di] in mm (needed for hole fill).
 */
export function postprocess(classes, n, h, w, rawVol, settings, spacing = null) {
  let mask = new Uint8Array(classes.length)
  let thresholdVoxels = 0
  for (let p = 0; p < classes.length; p++) {
    if (classes[p] === 2) {
      mask[p] = 1
      thresholdVoxels++
    }
  }
  const stats = {
    threshold_voxels: thresholdVoxels,
    hole_fill_added_voxels: 0,
    hole_fill_slices: [],
    gap_fill_added_voxels: 0,
    gap_fill_slices: [],
  }
  if (settings.holeFill) {
    if (!rawVol || !spacing) throw new Error('Hole fill needs the CT and its voxel spacing.')
    const r = fillLeadHoles(mask, classes, rawVol, n, h, w, spacing, settings.gapFillMinHu)
    mask = r.mask
    stats.hole_fill_added_voxels = r.added
    stats.hole_fill_slices = r.slices
  }
  if (settings.gapFill) {
    let allowed = null
    if (settings.gapFillHuCheck && rawVol) {
      allowed = new Uint8Array(n * h * w)
      const minHu = settings.gapFillMinHu
      for (let p = 0; p < allowed.length; p++) allowed[p] = rawVol[p] >= minHu ? 1 : 0
    }
    const r = fillSingleSliceGaps(mask, n, h, w, settings.gapFillTolerance, allowed)
    mask = r.mask
    stats.gap_fill_added_voxels = r.added
    stats.gap_fill_slices = r.slices
  }
  let total = 0
  for (let p = 0; p < mask.length; p++) total += mask[p]
  stats.mask_voxels = total
  return { mask, stats }
}
