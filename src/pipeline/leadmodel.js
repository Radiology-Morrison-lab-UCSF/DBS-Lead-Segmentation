// Port of the optional true-size lead model in tools/python/reference.py:
//   LEAD_MODELS, fit_lead_centerlines, rasterize_lead_model.
//
// Volumes are (K, J, I) stacks stored flat in C order (NIfTI file order): index = k*nj*ni + j*ni + i.
// Spacing is given as [dk, dj, di] in mm (pixdim[3], pixdim[2], pixdim[1]).

// Real lead diameters (mm); the CT "blooms" metal to roughly twice this.
export const LEAD_MODELS = {
  'Medtronic 3389 / 3387': 1.27,
  'Medtronic SenSight': 1.36, // B33005 / B33015
  'Boston Scientific Vercise': 1.3,
  'Abbott Infinity': 1.27,
}
export const LEAD_MODEL_CUSTOM = 'Custom'
export const DEFAULT_LEAD_MODEL = 'Medtronic 3389 / 3387'
export const LEAD_MODEL_SUFFIX = '_leadmodel'

// ---------------------------------------------------------------- small numeric helpers

/**
 * numpy.arange(start, stop, step): length ceil((stop - start) / step); values start + i*delta where numpy uses
 * delta = (start + step) - start, not step (e.g. arange(-10, 10, 0.05)[280] is 4.0000000000002, not 4.0).
 */
function arange(start, stop, step) {
  const n = Math.max(0, Math.ceil((stop - start) / step))
  const delta = start + step - start
  const out = new Float64Array(n)
  for (let i = 0; i < n; i++) out[i] = start + i * delta
  return out
}

/** numpy.percentile (default 'linear' method). */
function percentile(values, q) {
  const a = Float64Array.from(values).sort()
  const pos = (q / 100) * (a.length - 1)
  const lo = Math.floor(pos)
  const hi = Math.min(lo + 1, a.length - 1)
  return a[lo] + (a[hi] - a[lo]) * (pos - lo)
}

/**
 * Least-squares polynomial fit (as numpy.polyfit), done on a centred and scaled variable for numerical
 * stability. Returns a function p(z). Householder QR on the Vandermonde matrix.
 */
export function polyfit(x, y, degree) {
  const n = x.length
  const m = degree + 1
  let mu = 0
  for (const v of x) mu += v
  mu /= n
  let s = 0
  for (const v of x) s = Math.max(s, Math.abs(v - mu))
  s = s || 1
  // A (n×m, column-major), highest power first like numpy
  const A = Array.from({ length: m }, (_, c) => Float64Array.from(x, (v) => ((v - mu) / s) ** (degree - c)))
  const b = Float64Array.from(y)
  for (let c = 0; c < m; c++) {
    let norm = 0
    for (let r = c; r < n; r++) norm += A[c][r] ** 2
    norm = Math.sqrt(norm)
    if (norm === 0) continue
    const alpha = A[c][c] > 0 ? -norm : norm
    const v = new Float64Array(n)
    v[c] = A[c][c] - alpha
    for (let r = c + 1; r < n; r++) v[r] = A[c][r]
    let vv = 0
    for (let r = c; r < n; r++) vv += v[r] ** 2
    if (vv === 0) continue
    for (let cc = c; cc < m; cc++) {
      let d = 0
      for (let r = c; r < n; r++) d += v[r] * A[cc][r]
      const f = (2 * d) / vv
      for (let r = c; r < n; r++) A[cc][r] -= f * v[r]
    }
    let d = 0
    for (let r = c; r < n; r++) d += v[r] * b[r]
    const f = (2 * d) / vv
    for (let r = c; r < n; r++) b[r] -= f * v[r]
  }
  const coef = new Float64Array(m)
  for (let c = m - 1; c >= 0; c--) {
    let sum = b[c]
    for (let cc = c + 1; cc < m; cc++) sum -= A[cc][c] * coef[cc]
    coef[c] = A[c][c] !== 0 ? sum / A[c][c] : 0
  }
  const p = (z) => {
    const t = (z - mu) / s
    let acc = 0
    for (let c = 0; c < m; c++) acc = acc * t + coef[c]
    return acc
  }
  p.coef = coef
  p.mu = mu
  p.scale = s
  return p
}

/** scipy.ndimage.map_coordinates(order=1, mode='nearest') at one point; result rounded to float32. */
function trilinear(vol, nk, nj, ni, k, j, i) {
  const clamp = (v, n) => (v < 0 ? 0 : v > n - 1 ? n - 1 : v)
  k = clamp(k, nk)
  j = clamp(j, nj)
  i = clamp(i, ni)
  const k0 = Math.floor(k)
  const j0 = Math.floor(j)
  const i0 = Math.floor(i)
  const k1 = Math.min(k0 + 1, nk - 1)
  const j1 = Math.min(j0 + 1, nj - 1)
  const i1 = Math.min(i0 + 1, ni - 1)
  const fk = k - k0
  const fj = j - j0
  const fi = i - i0
  const at = (a, b, c) => vol[(a * nj + b) * ni + c]
  const c00 = at(k0, j0, i0) * (1 - fi) + at(k0, j0, i1) * fi
  const c01 = at(k0, j1, i0) * (1 - fi) + at(k0, j1, i1) * fi
  const c10 = at(k1, j0, i0) * (1 - fi) + at(k1, j0, i1) * fi
  const c11 = at(k1, j1, i0) * (1 - fi) + at(k1, j1, i1) * fi
  const c0 = c00 * (1 - fj) + c01 * fj
  const c1 = c10 * (1 - fj) + c11 * fj
  return Math.fround(c0 * (1 - fk) + c1 * fk)
}

/** 26-connected components in raster order (as scipy.ndimage.label). Returns arrays of voxel indices. */
function components26(mask, nk, nj, ni) {
  const nji = nj * ni
  const seen = new Uint8Array(mask.length)
  const queue = new Int32Array(mask.length)
  const comps = []
  for (let s = 0; s < mask.length; s++) {
    if (!mask[s] || seen[s]) continue
    seen[s] = 1
    let head = 0
    let tail = 0
    queue[tail++] = s
    while (head < tail) {
      const p = queue[head++]
      const k = (p / nji) | 0
      const rem = p - k * nji
      const j = (rem / ni) | 0
      const i = rem - j * ni
      for (let dk = -1; dk <= 1; dk++) {
        const kk = k + dk
        if (kk < 0 || kk >= nk) continue
        for (let dj = -1; dj <= 1; dj++) {
          const jj = j + dj
          if (jj < 0 || jj >= nj) continue
          for (let di = -1; di <= 1; di++) {
            const ii = i + di
            if (ii < 0 || ii >= ni) continue
            const q = (kk * nj + jj) * ni + ii
            if (mask[q] && !seen[q]) {
              seen[q] = 1
              queue[tail++] = q
            }
          }
        }
      }
    }
    comps.push(queue.slice(0, tail))
  }
  return comps
}

// ---------------------------------------------------------------- fit + rasterize

/**
 * Fit a centre line and tip to each lead (26-connected component of at least minVoxels) in a (K, J, I) mask.
 * tipAtMaxK: whether the deep (inferior) end is at high K. Returns leads like fit_lead_centerlines:
 * { py, px (functions z_mm → mm), z_top, z_tip, rms_mm, n_slices, metal_hu, brain_hu }.
 */
export function fitLeadCenterlines(mask, ct, dims, spacing, { tipAtMaxK = true, degree = 3, minVoxels = 200, endTrimMm = 1.5 } = {}) {
  const [nk, nj, ni] = dims
  const [dk, dj, di] = spacing
  const nji = nj * ni
  const leads = []
  for (const comp of components26(mask, nk, nj, ni)) {
    if (comp.length < minVoxels) continue
    // per-slice centroids
    const bySlice = new Map()
    for (const p of comp) {
      const k = (p / nji) | 0
      const rem = p - k * nji
      const j = (rem / ni) | 0
      const i = rem - j * ni
      let e = bySlice.get(k)
      if (!e) bySlice.set(k, (e = [0, 0, 0]))
      e[0]++
      e[1] += j
      e[2] += i
    }
    const order = [...bySlice.keys()].sort((a, b) => a - b)
    const zz = order.map((k) => k * dk)
    const yy = order.map((k) => (bySlice.get(k)[1] / bySlice.get(k)[0]) * dj)
    const xx = order.map((k) => (bySlice.get(k)[2] / bySlice.get(k)[0]) * di)
    const zMin = zz[0]
    const zMax = zz[zz.length - 1]
    const core = zz.map((z, n) => (z > zMin + endTrimMm && z < zMax - endTrimMm ? n : -1)).filter((n) => n >= 0)
    if (core.length < degree + 3) continue
    const zc = core.map((n) => zz[n])
    const py = polyfit(zc, core.map((n) => yy[n]), degree)
    const px = polyfit(zc, core.map((n) => xx[n]), degree)
    let ss = 0
    for (const n of core) ss += (py(zz[n]) - yy[n]) ** 2 + (px(zz[n]) - xx[n]) ** 2
    const rms = Math.sqrt(ss / core.length)

    // Tip: CT profile along the fitted line around the deep end (t > 0 = beyond the mask end).
    const [zEnd, zTop, sign] = tipAtMaxK ? [zMax, zMin, 1.0] : [zMin, zMax, -1.0]
    const zLimit = (nk - 1) * dk
    const ts = []
    const prof = []
    for (const t of arange(-10.0, 10.0, 0.05)) {
      const z = zEnd + sign * t
      if (!(z >= 0 && z <= zLimit)) continue
      ts.push(t)
      prof.push(trilinear(ct, nk, nj, ni, z / dk, py(z) / dj, px(z) / di))
    }
    const inside = prof.filter((_, n) => ts[n] > -10 && ts[n] < -1)
    const plateau = inside.length ? percentile(inside, 90) : Math.max(...prof)
    const beyond = prof.filter((_, n) => ts[n] > 4)
    const bg = beyond.length ? percentile(beyond, 50) : 40.0
    const half = Math.fround((plateau + bg) / 2.0) // numpy compares the float32 profile in float32
    let tTip = null
    for (let n = 0; n < ts.length; n++) if (ts[n] < 5 && prof[n] >= half) tTip = tTip === null ? ts[n] : Math.max(tTip, ts[n])
    tTip ??= 0.0
    leads.push({ py, px, z_top: zTop, z_tip: zEnd + sign * tTip, rms_mm: rms, n_slices: order.length, metal_hu: plateau, brain_hu: bg })
  }
  return leads
}

/** (K, J, I) Uint8Array of tubes of diameterMm along each fitted centre line, from its top to its tip. */
export function rasterizeLeadModel(dims, spacing, leads, diameterMm) {
  const [nk, nj, ni] = dims
  const sp = spacing
  const out = new Uint8Array(nk * nj * ni)
  const radius = diameterMm / 2.0
  for (const lead of leads) {
    const [z0, z1] = [lead.z_top, lead.z_tip].sort((a, b) => a - b)
    const zs = arange(z0, z1 + 1e-9, 0.05)
    const pts = Array.from(zs, (z) => [z, lead.py(z), lead.px(z)])
    // Same search box as the Python version (voxels outside it are never set).
    const lo = [0, 1, 2].map((a) => Math.max(Math.floor(Math.min(...pts.map((p) => p[a])) / sp[a]) - 2, 0))
    const hi = [0, 1, 2].map((a) => Math.min(Math.ceil(Math.max(...pts.map((p) => p[a])) / sp[a]) + 3, dims[a]))
    if (hi.some((h, a) => h <= lo[a])) continue
    // A voxel is in the tube when its nearest centre-line sample is within the radius; visit voxels near
    // each sample instead of querying every voxel.
    const reach = [0, 1, 2].map((a) => Math.ceil(radius / sp[a]) + 1)
    for (const p of pts) {
      const c = [0, 1, 2].map((a) => Math.round(p[a] / sp[a]))
      for (let k = Math.max(lo[0], c[0] - reach[0]); k <= Math.min(hi[0] - 1, c[0] + reach[0]); k++) {
        const dz = k * sp[0] - p[0]
        for (let j = Math.max(lo[1], c[1] - reach[1]); j <= Math.min(hi[1] - 1, c[1] + reach[1]); j++) {
          const dy = j * sp[1] - p[1]
          for (let i = Math.max(lo[2], c[2] - reach[2]); i <= Math.min(hi[2] - 1, c[2] + reach[2]); i++) {
            const dx = i * sp[2] - p[2]
            if (Math.sqrt(dz * dz + dy * dy + dx * dx) <= radius) out[(k * nj + j) * ni + i] = 1
          }
        }
      }
    }
  }
  return out
}

/** Summary per lead for logs and the UI (plain numbers, no functions). */
export function describeLeads(leads) {
  return leads.map((l) => ({
    n_slices: l.n_slices,
    rms_mm: l.rms_mm,
    z_top: l.z_top,
    z_tip: l.z_tip,
    length_mm: Math.abs(l.z_tip - l.z_top),
    metal_hu: l.metal_hu,
    brain_hu: l.brain_hu,
  }))
}
