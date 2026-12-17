// Batch file selection and output naming: the JS version of the batch helpers in tools/python/reference.py
// (find_batch_ct_files, batch_mask_path, sanitize_output_tag, lead_model_path, format_remaining_time).

export const BATCH_IMAGE_EXTENSIONS = ['.nii.gz', '.nii', '.nrrd']
export const DEFAULT_BATCH_PATTERN = '*CT*'
const SEGMENTATION_SUFFIX = '_segmentation'
const LEAD_MODEL_SUFFIX = '_leadmodel'

/** "name.nii.gz" → "name"; null if not a supported image type. */
export function stripImageExtension(filename) {
  const lower = filename.toLowerCase()
  for (const ext of BATCH_IMAGE_EXTENSIONS) if (lower.endsWith(ext)) return filename.slice(0, -ext.length)
  return null
}

/** Spaces → "_", only [A-Za-z0-9._-] kept, no leading/trailing "._-". */
export function sanitizeOutputTag(tag) {
  tag = (tag || '').trim().replace(/\s+/g, '_')
  return tag.replace(/[^A-Za-z0-9._-]/g, '').replace(/^[._-]+|[._-]+$/g, '')
}

/** "<ct name>[_<tag>]_segmentation.nii.gz" (same folder as the CT). */
export function batchMaskName(ctName, tag = '') {
  const base = stripImageExtension(ctName) ?? ctName
  tag = sanitizeOutputTag(tag)
  return `${base}${tag ? `_${tag}` : ''}${SEGMENTATION_SUFFIX}.nii.gz`
}

/** "<x>_segmentation.nii.gz" → "<x>_leadmodel_segmentation.nii.gz". */
export function leadModelNameForMask(maskName) {
  let base = stripImageExtension(maskName) ?? maskName
  if (base.toLowerCase().endsWith(SEGMENTATION_SUFFIX)) base = base.slice(0, -SEGMENTATION_SUFFIX.length)
  return `${base}${LEAD_MODEL_SUFFIX}${SEGMENTATION_SUFFIX}.nii.gz`
}

/** Python fnmatch.fnmatchcase as a RegExp (*, ?, [seq], [!seq]). */
export function globToRegExp(pattern) {
  let re = ''
  for (let i = 0; i < pattern.length; i++) {
    const c = pattern[i]
    if (c === '*') re += '.*'
    else if (c === '?') re += '.'
    else if (c === '[') {
      let j = i + 1
      if (pattern[j] === '!') j++
      if (pattern[j] === ']') j++
      while (j < pattern.length && pattern[j] !== ']') j++
      if (j >= pattern.length) re += '\\['
      else {
        let stuff = pattern.slice(i + 1, j).replace(/\\/g, '\\\\')
        if (stuff[0] === '!') stuff = '^' + stuff.slice(1)
        else if (stuff[0] === '^') stuff = '\\' + stuff
        re += `[${stuff}]`
        i = j
      }
    } else re += c.replace(/[.*+?^${}()|[\]\\/]/g, '\\$&')
  }
  return new RegExp(`^${re}$`, 's')
}

/**
 * Which of the given relative paths are CTs for a batch, sorted like os.walk + sorted():
 * case-insensitive pattern on the file name; hidden files/folders, *_segmentation.* and *.seg.* skipped.
 */
export function selectBatchFiles(relPaths, pattern = DEFAULT_BATCH_PATTERN) {
  const re = globToRegExp(((pattern || '').trim() || '*').toLowerCase())
  const keep = []
  for (const rel of relPaths) {
    const parts = rel.split('/')
    if (parts.some((p) => p.startsWith('.'))) continue
    const name = parts[parts.length - 1]
    const base = stripImageExtension(name)
    if (base === null) continue
    const lb = base.toLowerCase()
    if (lb.endsWith(SEGMENTATION_SUFFIX) || lb.endsWith('.seg')) continue
    if (re.test(name.toLowerCase())) keep.push(rel)
  }
  return keep.sort(walkOrder)
}

/** os.walk order with sorted dirs and files: a folder's files come before its subfolders. */
function walkOrder(a, b) {
  const pa = a.split('/')
  const pb = b.split('/')
  const n = Math.min(pa.length, pb.length)
  for (let i = 0; i < n; i++) {
    if (pa[i] === pb[i]) continue
    const aIsFile = i === pa.length - 1
    const bIsFile = i === pb.length - 1
    if (aIsFile !== bIsFile) return aIsFile ? -1 : 1
    return pa[i] < pb[i] ? -1 : 1
  }
  return pa.length - pb.length
}

/** "<1 min", "~7 min", "~1 h 20 min". */
export function formatRemainingTime(seconds) {
  // Python round() is round-half-to-even.
  const x = Math.max(0, seconds) / 60
  let minutes = Math.round(x)
  if (Math.abs(x % 1) === 0.5 && minutes % 2 !== 0) minutes -= 1
  if (minutes < 1) return '<1 min'
  if (minutes < 60) return `~${minutes} min`
  return `~${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, '0')} min`
}
