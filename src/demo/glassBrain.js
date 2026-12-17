// Home-page decoration in the style of make_implant_video.py: the MNI152 2009 brain surface as faint "glass"
// (public/brain/mni152_2009.mz3) with two DBS leads as smooth red tubes, in MNI millimetres.

export const BRAIN_MESH_URL = '/brain/mni152_2009.mz3'

// Bilateral leads to the subthalamic nuclei (MNI ≈ ±12, −13, −5). Each starts exactly where its path meets the
// brain surface (ray–mesh intersection with mni152_2009.mz3), i.e. at the burr hole.
const TIP = [[-12, -13, -5], [12, -13, -5]]
const ENTRY = [[-27.89, 7.95, 62.18], [27.65, 7.63, 61.16]]
const RADIUS = 0.9 // mm (a little thicker than a real 1.27 mm lead, so it reads at thumbnail size)

/** Tube of radius r from a to b with a rounded tip at b. */
function tube(a, b, r, sides = 24) {
  const d = b.map((v, i) => v - a[i])
  const len = Math.hypot(...d)
  const u = d.map((v) => v / len)
  const ref = Math.abs(u[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0]
  const cross = (p, q) => [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]]
  const norm = (p) => p.map((v) => v / Math.hypot(...p))
  const e1 = norm(cross(u, ref))
  const e2 = cross(u, e1)
  const verts = []
  const faces = []
  const rings = []
  const ring = (centre, radius) => {
    rings.push(verts.length / 3)
    for (let s = 0; s < sides; s++) {
      const t = (2 * Math.PI * s) / sides
      for (let k = 0; k < 3; k++) verts.push(centre[k] + radius * (Math.cos(t) * e1[k] + Math.sin(t) * e2[k]))
    }
  }
  ring(a, r)
  ring(b, r)
  for (let h = 1; h <= 6; h++) {
    const ang = (h / 6) * (Math.PI / 2)
    ring(b.map((v, k) => v + u[k] * r * Math.sin(ang)), r * Math.cos(ang) + 1e-3)
  }
  for (let q = 0; q < rings.length - 1; q++) {
    const [r0, r1] = [rings[q], rings[q + 1]]
    for (let s = 0; s < sides; s++) {
      const s1 = (s + 1) % sides
      faces.push(r0 + s, r0 + s1, r1 + s1, r0 + s, r1 + s1, r1 + s)
    }
  }
  return { verts, faces }
}

/** MZ3 (uncompressed): magic 0x5A4D, attr 3 (faces + vertices), nFace, nVert, nSkip, faces int32, vertices float32. */
function mz3({ verts, faces }) {
  const out = new ArrayBuffer(16 + faces.length * 4 + verts.length * 4)
  const dv = new DataView(out)
  dv.setUint16(0, 0x5a4d, true)
  dv.setUint16(2, 3, true)
  dv.setUint32(4, faces.length / 3, true)
  dv.setUint32(8, verts.length / 3, true)
  new Int32Array(out, 16, faces.length).set(faces)
  new Float32Array(out, 16 + faces.length * 4, verts.length).set(verts)
  return new Uint8Array(out)
}

/**
 * Both leads, each grown `frac` (0–1) of the way from its entry to its tip. The vertex count and order never
 * change, so the positions can be swapped in every frame (NiiVue updateMeshPositions).
 */
function leads(fracs = [1, 1]) {
  const verts = []
  const faces = []
  ENTRY.forEach((e, s) => {
    const f = Math.max(0, Math.min(1, fracs[s]))
    const end = e.map((v, k) => v + (TIP[s][k] - v) * Math.max(f, 1e-3))
    const t = tube(e, end, f > 0 ? RADIUS : 0) // radius 0 hides a lead that has not started
    const off = verts.length / 3
    verts.push(...t.verts)
    faces.push(...t.faces.map((x) => x + off))
  })
  return { verts, faces }
}

/** Both leads as one MZ3 mesh (full length). */
export function makeLeadsMesh() {
  return mz3(leads())
}

/** Vertex positions with each lead grown to `fracs[i]`. */
export function leadPositions(fracs) {
  return Float32Array.from(leads(fracs).verts)
}

// Timeline (seconds), after make_implant_video.py: a short intro, then both leads grow together with an
// ease-out that slows as they near the target, then they are held before the loop restarts.
const INTRO_S = 1.0
const GROW_S = 3.5
const HOLD_S = 3.0
export const LOOP_S = INTRO_S + GROW_S + HOLD_S

/** Grown fraction of each lead at time t (s) into the loop. */
export function leadFractions(t) {
  const u = ((t % LOOP_S) - INTRO_S) / GROW_S
  const f = u <= 0 ? 0 : u >= 1 ? 1 : 1 - (1 - u) ** 2 // ease-out
  return [f, f]
}
