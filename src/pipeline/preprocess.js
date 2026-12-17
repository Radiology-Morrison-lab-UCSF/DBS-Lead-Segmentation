// Port of preprocess_slice_batch (tools/python/reference.py), plus slice windowing and transposing.
//
// Volume layout: a NIfTI voxel array in file order (i fastest, then j, then k) is the same memory as
// a (K, J, I) C-order array, so "slice z" is the contiguous block [z*nx*ny, (z+1)*nx*ny) with
// rows = j, cols = i. The model was trained on (I, J) slices (MODEL_INPUT_TRANSPOSED), so the input
// tensor for slice z has H = nx, W = ny and in[i*ny + j] = vol[z*nx*ny + j*nx + i].

import { CT_CLIP_MAX, CT_CLIP_MIN, METAL_SKIP_MARGIN } from './constants.js'

/**
 * Write the preprocessed, transposed slice z into out (Float32Array, length nx*ny) at offset.
 * Clip to [-1024, 3071], then per-slice z-score (population std, as numpy's default).
 */
export function preprocessSliceInto(vol, nx, ny, z, out, offset = 0) {
  const n = nx * ny
  const base = z * n
  let sum = 0
  for (let p = 0; p < n; p++) {
    let v = vol[base + p]
    v = v < CT_CLIP_MIN ? CT_CLIP_MIN : v > CT_CLIP_MAX ? CT_CLIP_MAX : v
    sum += v
  }
  const mean = sum / n
  let ss = 0
  for (let p = 0; p < n; p++) {
    let v = vol[base + p]
    v = v < CT_CLIP_MIN ? CT_CLIP_MIN : v > CT_CLIP_MAX ? CT_CLIP_MAX : v
    const d = v - mean
    ss += d * d
  }
  const std = Math.sqrt(ss / n)
  const denom = std > 1e-8 ? std : 1.0
  for (let j = 0; j < ny; j++) {
    const row = base + j * nx
    for (let i = 0; i < nx; i++) {
      let v = vol[row + i]
      v = v < CT_CLIP_MIN ? CT_CLIP_MIN : v > CT_CLIP_MAX ? CT_CLIP_MAX : v
      out[offset + i * ny + j] = (v - mean) / denom
    }
  }
}

/** Copy model output for one slice ((I, J) layout, H = nx, W = ny) back into stack layout (rows j, cols i). */
export function untransposeSliceInto(src, srcOffset, nx, ny, dst, dstOffset) {
  for (let i = 0; i < nx; i++) {
    const r = srcOffset + i * ny
    for (let j = 0; j < ny; j++) dst[dstOffset + j * nx + i] = src[r + j]
  }
}

/**
 * Which slices to run: those with a voxel >= hu, plus `margin` slices either side.
 * Returns a Uint8Array of length nz (1 = run).
 */
export function metalSlices(vol, nx, ny, nz, hu, margin = METAL_SKIP_MARGIN) {
  const n = nx * ny
  const has = new Uint8Array(nz)
  for (let z = 0; z < nz; z++) {
    const base = z * n
    for (let p = 0; p < n; p++) {
      if (vol[base + p] >= hu) {
        has[z] = 1
        break
      }
    }
  }
  const keep = new Uint8Array(nz)
  for (let z = 0; z < nz; z++) {
    if (!has[z]) continue
    for (let d = -margin; d <= margin; d++) {
      const k = z + d
      if (k >= 0 && k < nz) keep[k] = 1
    }
  }
  return keep
}

/**
 * Like preprocessSliceInto, but writes only the window i0..i1 × j0..j1 (half-open) of slice z, transposed:
 * out[offset + (i - i0) * TJ + (j - j0)], TJ = j1 - j0. The z-score still uses the WHOLE slice.
 */
export function preprocessSliceWindowInto(vol, nx, ny, z, i0, i1, j0, j1, out, offset = 0) {
  const n = nx * ny
  const base = z * n
  let sum = 0
  for (let p = 0; p < n; p++) {
    let v = vol[base + p]
    v = v < CT_CLIP_MIN ? CT_CLIP_MIN : v > CT_CLIP_MAX ? CT_CLIP_MAX : v
    sum += v
  }
  const mean = sum / n
  let ss = 0
  for (let p = 0; p < n; p++) {
    let v = vol[base + p]
    v = v < CT_CLIP_MIN ? CT_CLIP_MIN : v > CT_CLIP_MAX ? CT_CLIP_MAX : v
    const d = v - mean
    ss += d * d
  }
  const std = Math.sqrt(ss / n)
  const denom = std > 1e-8 ? std : 1.0
  const TJ = j1 - j0
  for (let j = j0; j < j1; j++) {
    const row = base + j * nx
    for (let i = i0; i < i1; i++) {
      let v = vol[row + i]
      v = v < CT_CLIP_MIN ? CT_CLIP_MIN : v > CT_CLIP_MAX ? CT_CLIP_MAX : v
      out[offset + (i - i0) * TJ + (j - j0)] = (v - mean) / denom
    }
  }
}

/** Model output tile ((I, J) layout, TI × TJ) back to stack layout (J, I): dst[dstOffset + jj * TI + ii]. */
export function untransposeTileInto(src, srcOffset, TI, TJ, dst, dstOffset) {
  for (let ii = 0; ii < TI; ii++) {
    const r = srcOffset + ii * TJ
    for (let jj = 0; jj < TJ; jj++) dst[dstOffset + jj * TI + ii] = src[r + jj]
  }
}
