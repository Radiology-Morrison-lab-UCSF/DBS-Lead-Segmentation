// Deskulling: blank everything outside a brain mask. The mask comes from Brainchop's MindGrab model (worker.js).
import { CT_CLIP_MIN } from './constants.js'
import { gunzip, isGzip, parseHeader } from './nifti.js'

// NIfTI datatype → [DataView setter, lowest value, highest value] (null limits: floating point).
const WRITE = {
  2: ['setUint8', 0, 255],
  4: ['setInt16', -32768, 32767],
  8: ['setInt32', -2147483648, 2147483647],
  16: ['setFloat32', null, null],
  64: ['setFloat64', null, null],
  256: ['setInt8', -128, 127],
  512: ['setUint16', 0, 65535],
  768: ['setUint32', 0, 4294967295],
}

/**
 * Copy of a CT (.nii or .nii.gz bytes) with every voxel outside `mask` set to air (CT_CLIP_MIN HU). Voxels inside
 * keep their exact stored values; the header is unchanged. Returns uncompressed .nii bytes.
 */
export async function applyBrainMask(ctBytes, mask) {
  const out = isGzip(ctBytes) ? await gunzip(ctBytes) : ctBytes.slice()
  const h = parseHeader(out)
  const n = h.dim[1] * h.dim[2] * (h.dim[0] >= 3 ? Math.max(1, h.dim[3]) : 1)
  if (mask.length !== n) throw new Error('The brain mask and CT are on different grids.')
  const write = WRITE[h.datatype]
  if (!write) throw new Error(`Unsupported NIfTI datatype ${h.datatype}.`)
  const [setter, lo, hi] = write
  const slope = Number.isFinite(h.sclSlope) && h.sclSlope !== 0 ? h.sclSlope : 1
  const inter = Number.isFinite(h.sclInter) && Number.isFinite(h.sclSlope) && h.sclSlope !== 0 ? h.sclInter : 0
  let air = (CT_CLIP_MIN - inter) / slope
  if (lo !== null) air = Math.min(hi, Math.max(lo, Math.round(air)))
  const size = h.bitpix / 8
  const fill = new Uint8Array(size)
  new DataView(fill.buffer)[setter](0, air, h.littleEndian)
  let o = Math.round(h.voxOffset)
  for (let p = 0; p < n; p++, o += size) {
    if (mask[p] > 0) continue
    for (let b = 0; b < size; b++) out[o + b] = fill[b]
  }
  return out
}
