// Reorder a CT stored in another orientation (e.g. sagittally, PSR) to LAS, the axial orientation the model was
// trained on, and put results back. Only the order of the voxels changes: no interpolation, so it is lossless and
// exactly undone. A CT already stored LAS (or with no orientation in its header) is left as it is.
import { ijkToRas3x3 } from './nifti.js'

const TARGET_SIGN = [-1, 1, 1] // LAS: array axes 0, 1, 2 point to Left (-x), Anterior (+y), Superior (+z) in RAS
const LETTERS = [['L', 'R'], ['P', 'A'], ['I', 'S']] // [negative, positive] per RAS axis

/**
 * For each array axis: the RAS axis it is closest to and its sign (like nibabel's io_orientation, for the near-
 * axis-aligned axes of a CT). Returns [{ world, sign }, …] for axes i, j, k, or null if the header has no geometry.
 */
export function axisDirections(header) {
  if (!(header.sformCode > 0) && !(header.qformCode > 0)) return null
  const M = ijkToRas3x3(header) // M[world][axis]
  const used = new Set()
  const out = []
  // assign the most clearly aligned axes first, so an oblique axis can't take another axis's direction
  const order = [0, 1, 2].sort((a, b) => strength(M, b) - strength(M, a))
  for (const a of order) {
    let best = -1
    for (let w = 0; w < 3; w++) if (!used.has(w) && (best < 0 || Math.abs(M[w][a]) > Math.abs(M[best][a]))) best = w
    if (best < 0 || M[best][a] === 0) return null
    used.add(best)
    out[a] = { world: best, sign: Math.sign(M[best][a]) }
  }
  return out
}

function strength(M, a) {
  const v = [0, 1, 2].map((w) => Math.abs(M[w][a]))
  const n = Math.hypot(...v)
  return n ? Math.max(...v) / n : 0
}

/** Orientation code of the stored array, e.g. "LAS" or "PSR" ("?" without geometry). */
export function orientationCode(header) {
  const d = axisDirections(header)
  return d ? d.map(({ world, sign }) => LETTERS[world][sign > 0 ? 1 : 0]).join('') : '?'
}

/**
 * The reordering of a CT ({ header, nx, ny, nz }) to LAS, or null when none is needed. Returns
 *   from       the stored orientation code, e.g. "PSR"
 *   nx, ny, nz the LAS array size
 *   header     a header for the LAS array with what the pipeline reads: pixdim (spacing) and srow (axis directions)
 *   toLas(a)   a volume in the stored order → the same values in LAS order (same type)
 *   toStored(a) a LAS-order volume → the stored order (same type)
 */
export function lasReorder(ct) {
  const dirs = axisDirections(ct.header)
  if (!dirs) return null
  const flips = dirs.map(({ world, sign }) => sign !== TARGET_SIGN[world])
  if (dirs.every(({ world }, a) => world === a) && !flips.some(Boolean)) return null // already LAS
  const oldN = [ct.nx, ct.ny, ct.nz]
  const newN = [0, 0, 0]
  dirs.forEach(({ world }, a) => { newN[world] = oldN[a] })
  const newStride = [1, newN[0], newN[0] * newN[1]]
  // offsets[a][x]: where coordinate x along stored axis a lands in the LAS array
  const offsets = dirs.map(({ world }, a) => {
    const n = oldN[a]
    const o = new Int32Array(n)
    for (let x = 0; x < n; x++) o[x] = (flips[a] ? n - 1 - x : x) * newStride[world]
    return o
  })
  const [oi, oj, ok] = offsets
  const [nx, ny, nz] = oldN
  const map = (src, dst, forward) => {
    let p = 0
    for (let k = 0; k < nz; k++) {
      for (let j = 0; j < ny; j++) {
        const base = ok[k] + oj[j]
        if (forward) for (let i = 0; i < nx; i++) dst[base + oi[i]] = src[p++]
        else for (let i = 0; i < nx; i++) dst[p++] = src[base + oi[i]]
      }
    }
    return dst
  }
  // header for the LAS array: column `world` = stored axis a's direction, negated if flipped
  const M = ijkToRas3x3(ct.header)
  const srow = [0, 1, 2].map(() => [0, 0, 0, 0])
  const pixdim = [1, 0, 0, 0, 0, 0, 0, 0]
  dirs.forEach(({ world }, a) => {
    for (let w = 0; w < 3; w++) srow[w][world] = flips[a] ? -M[w][a] : M[w][a]
    pixdim[1 + world] = Math.abs(ct.header.pixdim[1 + a])
  })
  return {
    from: orientationCode(ct.header),
    nx: newN[0],
    ny: newN[1],
    nz: newN[2],
    header: { pixdim, sformCode: 1, qformCode: 0, srow },
    toLas: (a) => map(a, new a.constructor(a.length), true),
    toStored: (a) => map(a, new a.constructor(a.length), false),
  }
}
