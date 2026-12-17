// A batch "source" is a folder of files the browser can read, and maybe write.
//
// - From a FileSystemDirectoryHandle (Chrome/Edge: Open → Folder, or a dropped folder): masks are written next
//   to each CT once the user grants write access.
// - From a plain file list (<input webkitdirectory>, or a dropped folder in other browsers): read-only; outputs
//   are collected into a ZIP download instead.
//
// Every source: { name, writable, files: Map<rel, entry>, getFile(rel), exists(rel), read(rel),
//                 write(rel, bytes) (writable only), requestWrite() }

const isHidden = (name) => name.startsWith('.')

/** Recursively list a directory handle (hidden folders are not entered). */
async function walkHandle(dir, prefix, out) {
  for await (const [name, handle] of dir.entries()) {
    if (handle.kind === 'directory') {
      if (!isHidden(name)) await walkHandle(handle, `${prefix}${name}/`, out)
    } else out.set(`${prefix}${name}`, { handle, dir })
  }
}

export async function sourceFromDirectoryHandle(root) {
  const files = new Map()
  await walkHandle(root, '', files)
  const src = {
    kind: 'fs',
    name: root.name,
    files,
    writable: (await root.queryPermission?.({ mode: 'readwrite' })) === 'granted',
    async requestWrite() {
      if (src.writable) return true
      try {
        src.writable = (await root.requestPermission({ mode: 'readwrite' })) === 'granted'
      } catch {
        src.writable = false
      }
      return src.writable
    },
    getFile: (rel) => files.get(rel).handle.getFile(),
    exists: (rel) => files.has(rel),
    read: async (rel) => new Uint8Array(await (await files.get(rel).handle.getFile()).arrayBuffer()),
    async write(rel, bytes) {
      const parts = rel.split('/')
      let dir = root
      for (const p of parts.slice(0, -1)) dir = await dir.getDirectoryHandle(p, { create: true })
      const fh = await dir.getFileHandle(parts[parts.length - 1], { create: true })
      const w = await fh.createWritable()
      await w.write(bytes)
      await w.close()
      files.set(rel, { handle: fh, dir })
    },
  }
  return src
}

/** Files from <input webkitdirectory> (webkitRelativePath = "<folder>/<rel>") or a list of { rel, file }. */
export function sourceFromFileList(list, name) {
  const files = new Map()
  for (const item of list) {
    if (item instanceof File) {
      const parts = (item.webkitRelativePath || item.name).split('/')
      name ??= parts.length > 1 ? parts[0] : 'folder'
      const rel = parts.length > 1 ? parts.slice(1).join('/') : parts[0]
      files.set(rel, { file: item })
    } else files.set(item.rel, { file: item.file })
  }
  return {
    kind: 'files',
    name: name || 'folder',
    files,
    writable: false,
    requestWrite: async () => false,
    getFile: async (rel) => files.get(rel).file,
    exists: (rel) => files.has(rel),
    read: async (rel) => new Uint8Array(await files.get(rel).file.arrayBuffer()),
  }
}

/** Read a dropped folder via the older entries API (read-only fallback). */
export async function filesFromDirectoryEntry(entry, prefix = '') {
  const out = []
  const reader = entry.createReader()
  for (;;) {
    const batch = await new Promise((res, rej) => reader.readEntries(res, rej))
    if (!batch.length) break
    for (const e of batch) {
      if (e.isDirectory) {
        if (!isHidden(e.name)) out.push(...(await filesFromDirectoryEntry(e, `${prefix}${e.name}/`)))
      } else out.push({ rel: `${prefix}${e.name}`, file: await new Promise((res, rej) => e.file(res, rej)) })
    }
  }
  return out
}

/** From a drop event: a source for the first dropped folder, or null if no folder was dropped. */
export async function sourceFromDrop(dataTransfer) {
  const item = [...(dataTransfer?.items || [])].find((i) => i.kind === 'file')
  if (!item) return null
  // Grab both handles synchronously: the DataTransfer is cleared after the first await.
  const handlePromise = item.getAsFileSystemHandle?.()
  const entry = item.webkitGetAsEntry?.()
  const handle = handlePromise ? await handlePromise.catch(() => null) : null
  if (handle?.kind === 'directory') return sourceFromDirectoryHandle(handle)
  if (entry?.isDirectory) return sourceFromFileList(await filesFromDirectoryEntry(entry), entry.name)
  return null
}

export const canPickDirectory = () => typeof window.showDirectoryPicker === 'function'
