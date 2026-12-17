// Minimal NIfTI-1 reader/writer (single file .nii / .nii.gz). Works in workers, the main thread and Node.
//
// readNifti → { header (raw 348 bytes + parsed fields), data: Float32Array (scl_slope/inter applied, first
// volume only), nx, ny, nz }. writeMaskNifti copies the CT header (so geometry is identical), switches it
// to uint8 / slope 1 / inter 0 and appends the mask.

const DT = {
  2: [Uint8Array, 1], // uint8
  4: [Int16Array, 2], // int16
  8: [Int32Array, 4], // int32
  16: [Float32Array, 4], // float32
  64: [Float64Array, 8], // float64
  256: [Int8Array, 1], // int8
  512: [Uint16Array, 2], // uint16
  768: [Uint32Array, 4], // uint32
}

export function isGzip(bytes) {
  return bytes.length > 2 && bytes[0] === 0x1f && bytes[1] === 0x8b
}

async function streamThrough(bytes, transform) {
  const stream = new Blob([bytes]).stream().pipeThrough(transform)
  return new Uint8Array(await new Response(stream).arrayBuffer())
}

export const gunzip = (bytes) => streamThrough(bytes, new DecompressionStream('gzip'))
export const gzip = (bytes) => streamThrough(bytes, new CompressionStream('gzip'))

export function parseHeader(bytes) {
  if (bytes.length < 348) throw new Error('File is too small to be NIfTI.')
  const dv = new DataView(bytes.buffer, bytes.byteOffset, 348)
  let le = true
  let size = dv.getInt32(0, true)
  if (size !== 348) {
    if (dv.getInt32(0, false) === 348) le = false
    else if (size === 540 || dv.getInt32(0, false) === 540) throw new Error('NIfTI-2 files are not supported yet; please save as NIfTI-1.')
    else throw new Error('Not a NIfTI-1 file (bad header size).')
  }
  const i16 = (o) => dv.getInt16(o, le)
  const f32 = (o) => dv.getFloat32(o, le)
  const dim = Array.from({ length: 8 }, (_, k) => i16(40 + 2 * k))
  const pixdim = Array.from({ length: 8 }, (_, k) => f32(76 + 4 * k))
  const magic = String.fromCharCode(bytes[344], bytes[345], bytes[346])
  if (magic !== 'n+1') throw new Error(`Unsupported NIfTI magic "${magic}" (only single-file .nii/.nii.gz).`)
  return {
    littleEndian: le,
    dim,
    pixdim,
    datatype: i16(70),
    bitpix: i16(72),
    voxOffset: f32(108),
    sclSlope: f32(112),
    sclInter: f32(116),
    qformCode: i16(252),
    sformCode: i16(254),
    srow: [0, 1, 2].map((r) => [0, 1, 2, 3].map((c) => f32(280 + 16 * r + 4 * c))),
    quatern: [f32(256), f32(260), f32(264)],
    raw: bytes.slice(0, 348),
  }
}

/** Read a .nii or .nii.gz (ArrayBuffer/Uint8Array). Returns { header, data: Float32Array, nx, ny, nz }. */
export async function readNifti(input) {
  let bytes = input instanceof Uint8Array ? input : new Uint8Array(input)
  if (isGzip(bytes)) bytes = await gunzip(bytes)
  const header = parseHeader(bytes)
  const [ndim, nx, ny, nzRaw] = header.dim
  if (ndim < 2) throw new Error('Image must be at least 2D.')
  const nz = ndim >= 3 ? Math.max(1, nzRaw) : 1
  const entry = DT[header.datatype]
  if (!entry) throw new Error(`Unsupported NIfTI datatype ${header.datatype}.`)
  const [Ctor, size] = entry
  const n = nx * ny * nz
  const off = Math.round(header.voxOffset)
  if (off + n * size > bytes.length) throw new Error('NIfTI file is truncated.')
  const data = new Float32Array(n)
  const nativeLE = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1
  if (header.littleEndian === nativeLE && (bytes.byteOffset + off) % size === 0) {
    const src = new Ctor(bytes.buffer, bytes.byteOffset + off, n)
    for (let p = 0; p < n; p++) data[p] = src[p]
  } else {
    const dv = new DataView(bytes.buffer, bytes.byteOffset + off, n * size)
    const le = header.littleEndian
    const get = {
      2: (o) => dv.getUint8(o), 4: (o) => dv.getInt16(o, le), 8: (o) => dv.getInt32(o, le),
      16: (o) => dv.getFloat32(o, le), 64: (o) => dv.getFloat64(o, le), 256: (o) => dv.getInt8(o),
      512: (o) => dv.getUint16(o, le), 768: (o) => dv.getUint32(o, le),
    }[header.datatype]
    for (let p = 0; p < n; p++) data[p] = get(p * size)
  }
  const slope = header.sclSlope
  if (Number.isFinite(slope) && slope !== 0 && (slope !== 1 || header.sclInter !== 0)) {
    const inter = Number.isFinite(header.sclInter) ? header.sclInter : 0
    for (let p = 0; p < n; p++) data[p] = data[p] * slope + inter
  }
  return { header, data, nx, ny, nz }
}

/** Build a .nii (uint8) with the CT's geometry. Set gz to gzip it. Returns Uint8Array. */
export async function writeMaskNifti(ctHeader, mask, { gz = true } = {}) {
  const out = new Uint8Array(352 + mask.length)
  out.set(ctHeader.raw, 0)
  const dv = new DataView(out.buffer)
  const le = ctHeader.littleEndian
  const ndim = Math.min(3, ctHeader.dim[0])
  dv.setInt16(40, ndim, le)
  for (let k = ndim + 1; k < 8; k++) dv.setInt16(40 + 2 * k, 1, le)
  dv.setInt16(70, 2, le) // datatype uint8
  dv.setInt16(72, 8, le) // bitpix
  dv.setFloat32(108, 352, le) // vox_offset
  dv.setFloat32(112, 1, le) // scl_slope
  dv.setFloat32(116, 0, le) // scl_inter
  dv.setFloat32(124, 1, le) // cal_max
  dv.setFloat32(128, 0, le) // cal_min
  out.set([0, 0, 0, 0], 348) // no extensions
  out.set(mask, 352)
  return gz ? gzip(out) : out
}

/**
 * Voxel → RAS rotation/scale (3×3): the sform when sform_code > 0, else the qform.
 */
export function ijkToRas3x3(header) {
  if (header.sformCode > 0) return header.srow.map((r) => r.slice(0, 3))
  const [b, c, d] = header.quatern
  const a = Math.sqrt(Math.max(0, 1 - (b * b + c * c + d * d)))
  const qfac = header.pixdim[0] < 0 ? -1 : 1
  const R = [
    [a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
    [2 * (b * c + a * d), a * a + c * c - b * b - d * d, 2 * (c * d - a * b)],
    [2 * (b * d - a * c), 2 * (c * d + a * b), a * a + d * d - c * c - b * b],
  ]
  const [dx, dy, dz] = [header.pixdim[1], header.pixdim[2], header.pixdim[3] * qfac]
  return R.map((row) => [row[0] * dx, row[1] * dy, row[2] * dz])
}

/** The deep (inferior) lead end is at high K when superior (S) decreases with K. */
export function tipAtMaxK(header) {
  return ijkToRas3x3(header)[2][2] < 0
}

/** "sub-01_ct.nii.gz" → "sub-01_ct_segmentation.nii.gz". */
export function maskFileName(ctName, suffix = '_segmentation') {
  const base = ctName.replace(/\.nii(\.gz)?$/i, '')
  return `${base}${suffix}.nii.gz`
}

/** "sub-01_ct.nii.gz" → "sub-01_ct_leadmodel_segmentation.nii.gz" (lead_model_path). */
export function leadModelFileName(ctName) {
  return maskFileName(ctName, '_leadmodel_segmentation')
}
