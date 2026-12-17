// Fast mode: run the network only on a box around the leads (tools/python/crop_experiment.py has the evaluation).
//
// The box starts at the "lead metal" (raw CT ≥ CROP_METAL_HU, keeping only 26-connected pieces that span at least
// CROP_MIN_SLICES slices, so stray bright specks don't widen it) plus CROP_MARGIN px in-plane and CROP_GROW_Z
// slices, with in-plane sides rounded up to multiples of 16. After a pass, any face of the box that the predicted
// lead (prob > hole-fill low threshold) touches grows, and the pass is repeated, so a lead is never cut off.
//
// Not identical to the full-slice result: the U-Net's wide context means cropping nudges logits everywhere, and the
// 0.99999398 threshold is very sensitive to that (~330 voxels differ per CT). Against manual labels it was as good
// (mean Dice 0.926 vs 0.922 full, 6 CTs). Volumes are (K, J, I) stacks in NIfTI file order.

export const CROP_METAL_HU = 2000
export const CROP_MIN_SLICES = 15
export const CROP_MARGIN = 128
export const CROP_GROW_PX = 32
export const CROP_GROW_Z = 8
export const CROP_MAX_PASSES = 6

/** [a, b) covering lo..hi plus margin, length a multiple of `mult` (or the whole axis), inside [0, size). */
export function span(lo, hi, margin, size, mult = 16) {
  let a = lo - margin
  const b = hi + margin + 1
  const length = Math.min(size, Math.ceil((b - a) / mult) * mult)
  a = Math.min(Math.max(a - Math.floor((length - (b - a)) / 2), 0), size - length)
  return [a, a + length]
}

/** Bounding box (z, j, i min/max) of lead metal, or null when there is none. */
export function leadMetalExtent(vol, nk, nj, ni, hu = CROP_METAL_HU, minSlices = CROP_MIN_SLICES) {
  const n = vol.length
  const nji = nj * ni
  const seen = new Uint8Array(n)
  const queue = new Int32Array(n)
  const all = { z0: Infinity, z1: -1, j0: Infinity, j1: -1, i0: Infinity, i1: -1 }
  const kept = { ...all }
  const grow = (box, e) => {
    box.z0 = Math.min(box.z0, e.z0); box.z1 = Math.max(box.z1, e.z1)
    box.j0 = Math.min(box.j0, e.j0); box.j1 = Math.max(box.j1, e.j1)
    box.i0 = Math.min(box.i0, e.i0); box.i1 = Math.max(box.i1, e.i1)
  }
  for (let s = 0; s < n; s++) {
    if (seen[s] || !(vol[s] >= hu)) continue
    const e = { z0: Infinity, z1: -1, j0: Infinity, j1: -1, i0: Infinity, i1: -1 }
    let head = 0
    let tail = 0
    queue[tail++] = s
    seen[s] = 1
    while (head < tail) {
      const p = queue[head++]
      const k = (p / nji) | 0
      const rem = p - k * nji
      const j = (rem / ni) | 0
      const i = rem - j * ni
      if (k < e.z0) e.z0 = k
      if (k > e.z1) e.z1 = k
      if (j < e.j0) e.j0 = j
      if (j > e.j1) e.j1 = j
      if (i < e.i0) e.i0 = i
      if (i > e.i1) e.i1 = i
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
            if (!seen[q] && vol[q] >= hu) {
              seen[q] = 1
              queue[tail++] = q
            }
          }
        }
      }
    }
    grow(all, e)
    if (e.z1 - e.z0 + 1 >= minSlices) grow(kept, e)
  }
  if (all.z1 < 0) return null
  return kept.z1 >= 0 ? kept : all
}

/** Initial box { z0, z1, j0, j1, i0, i1 } (half-open) from the metal extent. */
export function initialBox(ext, nk, nj, ni, margin = CROP_MARGIN) {
  const [j0, j1] = span(ext.j0, ext.j1, margin, nj)
  const [i0, i1] = span(ext.i0, ext.i1, margin, ni)
  return { z0: Math.max(ext.z0 - CROP_GROW_Z, 0), z1: Math.min(ext.z1 + CROP_GROW_Z + 1, nk), j0, j1, i0, i1 }
}

/**
 * Faces of the box touched by tile voxels marked in `hit` (Uint8Array over the box, layout (z, j, i)), ignoring
 * faces on the image edge. Returns the grown box, or null when nothing touches.
 */
export function growBox(box, hit, nk, nj, ni) {
  const TZ = box.z1 - box.z0
  const TJ = box.j1 - box.j0
  const TI = box.i1 - box.i0
  const at = (z, j, i) => hit[(z * TJ + j) * TI + i]
  const face = { z0: false, z1: false, j0: false, j1: false, i0: false, i1: false }
  for (let z = 0; z < TZ; z++)
    for (let j = 0; j < TJ; j++)
      for (let i = 0; i < TI; i++) {
        if (!at(z, j, i)) continue
        if (z === 0) face.z0 = true
        if (z === TZ - 1) face.z1 = true
        if (j === 0) face.j0 = true
        if (j === TJ - 1) face.j1 = true
        if (i === 0) face.i0 = true
        if (i === TI - 1) face.i1 = true
      }
  if (box.z0 === 0) face.z0 = false
  if (box.z1 === nk) face.z1 = false
  if (box.j0 === 0) face.j0 = false
  if (box.j1 === nj) face.j1 = false
  if (box.i0 === 0) face.i0 = false
  if (box.i1 === ni) face.i1 = false
  if (!Object.values(face).some(Boolean)) return null
  const b = { ...box }
  if (face.z0) b.z0 = Math.max(b.z0 - CROP_GROW_Z, 0)
  if (face.z1) b.z1 = Math.min(b.z1 + CROP_GROW_Z, nk)
  if (face.j0 || face.j1) [b.j0, b.j1] = span(b.j0 - (face.j0 ? CROP_GROW_PX : 0), b.j1 - 1 + (face.j1 ? CROP_GROW_PX : 0), 0, nj)
  if (face.i0 || face.i1) [b.i0, b.i1] = span(b.i0 - (face.i0 ? CROP_GROW_PX : 0), b.i1 - 1 + (face.i1 ? CROP_GROW_PX : 0), 0, ni)
  return b
}
