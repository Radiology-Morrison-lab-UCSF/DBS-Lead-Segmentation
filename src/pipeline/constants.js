// Pipeline defaults. They match tools/python/reference.py and models/manifest.json, which
// tools/python/export_onnx.py writes from it.

export const PROBABILITY_THRESHOLD = 0.99999398 // DEFAULT_PROBABILITY_THRESHOLD
export const HOLE_FILL_ENABLED = true // DEFAULT_HOLE_FILL_ENABLED
export const HOLE_FILL_LOW_THRESHOLD = 0.75 // DEFAULT_HOLE_FILL_LOW_THRESHOLD
export const HOLE_MAX_GAP_MM = 4.0 // longest run of missing slices that is filled
export const HOLE_WEAK_FRACTION = 0.5 // a slice under this fraction of the lead's usual size nearby is a hole
export const HOLE_RADIUS_MM = 2.0 // filled voxels lie within this distance of the line between the good slices
export const HOLE_MIN_SLICES = 10 // shorter pieces are not leads
export const HOLE_NEIGHBOURS = 5 // "usual size" = median of the nonzero sizes within this many slices
export const GAP_FILL_ENABLED = true
export const GAP_FILL_TOLERANCE = 1 // DEFAULT_GAP_FILL_TOLERANCE (in-plane pixels)
export const GAP_FILL_HU_CHECK = true
export const GAP_FILL_MIN_HU = 1500.0 // DEFAULT_GAP_FILL_MIN_HU
export const MODEL_INPUT_TRANSPOSED = true // slices are shown to the model as (I, J)
export const ENSEMBLE_FOLDS = [1, 2, 3, 4, 5]
export const CT_CLIP_MIN = -1024
export const CT_CLIP_MAX = 3071
export const SEGMENTATION_SUFFIX = '_segmentation'

// Web-only speed-up (off by default; saves about 11%): slices with no voxel >= METAL_SKIP_HU (and none within METAL_SKIP_MARGIN slices)
// are not run through the network; their probability is 0.
export const METAL_SKIP_ENABLED = false
export const METAL_SKIP_HU = 1000.0
export const METAL_SKIP_MARGIN = 2

export const DEFAULT_SETTINGS = Object.freeze({
  threshold: PROBABILITY_THRESHOLD,
  holeFill: HOLE_FILL_ENABLED,
  holeFillLow: HOLE_FILL_LOW_THRESHOLD,
  gapFill: GAP_FILL_ENABLED,
  gapFillTolerance: GAP_FILL_TOLERANCE,
  gapFillHuCheck: GAP_FILL_HU_CHECK,
  gapFillMinHu: GAP_FILL_MIN_HU,
  skipMetalFree: METAL_SKIP_ENABLED,
  cropToLeads: false, // fast mode: segment only a box around the leads (src/pipeline/crop.js); not identical to normal mode
  metalSkipHu: METAL_SKIP_HU,
  folds: '1', // model menu: '1'…'5' or '1,2,3,4,5' (ensemble)
  leadModel: '', // '' = off, a LEAD_MODELS name, or 'Custom'
  leadDiameterCustom: 0, // Custom lead diameter (mm); starts at 0.00 each session and must be set (0.5–3 mm)
  crosshairs: true, // viewer only
  batchSize: 1, // fastest on WebGPU in benchmarks (1: 146, 4: 179, 8: 171 ms/slice)
  backend: 'auto', // auto | webgpu | wasm
})
