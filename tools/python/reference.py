"""Python reference implementation of the LeadSeg pipeline.

Constants, preprocessing, 3D post-processing, the true-size lead model, batch file naming and the U-Net. The
browser code in src/ reproduces it exactly.

Trained checkpoints (model_1.pth ... model_5.pth): weights/ in this repo (git-ignored), or env ``LEADSEG_WEIGHTS``.
"""
from __future__ import annotations

import fnmatch
import math
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_DIR = Path(os.environ.get("LEADSEG_WEIGHTS", ROOT / "weights"))

DBS_LEAD_GLOBAL_ZSCORE_MEAN: float | None = None
DBS_LEAD_GLOBAL_ZSCORE_STD: float | None = None
DEFAULT_PROBABILITY_THRESHOLD = 0.99999398
ENSEMBLE_FOLDS = (1, 2, 3, 4, 5)
MODEL_INPUT_TRANSPOSED = True

def volume_slices_to_stack(vol: np.ndarray, slice_axis: int) -> np.ndarray:
    """Move slice axis to leading dimension: (N, H, W) float32."""
    if slice_axis < 0 or slice_axis > 2:
        raise ValueError("slice_axis must be 0, 1, or 2")
    return np.moveaxis(vol.astype(np.float32, copy=False), slice_axis, 0)


def preprocess_slice_batch(
    stack_hw: np.ndarray,
    *,
    apply_ct_windowing: bool,
    apply_slice_zscore: bool,
) -> np.ndarray:
    """Vectorized preprocessing for (N, H, W) slices; matches per-slice semantics."""
    x = np.asarray(stack_hw, dtype=np.float32, order="C")
    if apply_ct_windowing:
        np.clip(x, -1024, 3071, out=x)
    if apply_slice_zscore:
        gm = DBS_LEAD_GLOBAL_ZSCORE_MEAN
        gs = DBS_LEAD_GLOBAL_ZSCORE_STD
        if gm is not None and gs is not None and gs > 1e-8:
            x -= gm
            x /= gs
        else:
            m = x.mean(axis=(1, 2), keepdims=True)
            s = x.std(axis=(1, 2), keepdims=True)
            denom = np.where(s > 1e-8, s, 1.0)
            x = (x - m) / denom
    return x


def postprocess_mask_batch(prob: np.ndarray, threshold: float) -> np.ndarray:
    clipped = np.clip(prob, 0.0, 1.0)
    return (clipped > threshold).astype(np.uint8)

DEFAULT_GAP_FILL_TOLERANCE = 1
DEFAULT_GAP_FILL_MIN_HU = 1500.0
DEFAULT_HOLE_FILL_ENABLED = True
DEFAULT_HOLE_FILL_LOW_THRESHOLD = 0.75  # inside a hole, voxels above this probability (or bright metal) may be added
HOLE_MAX_GAP_MM = 4.0  # longest run of missing slices that is filled
HOLE_WEAK_FRACTION = 0.5  # a slice under this fraction of the lead's usual size nearby is a hole
HOLE_RADIUS_MM = 2.0  # filled voxels lie within this distance of the line between the good slices
HOLE_MIN_SLICES = 10  # shorter pieces are not leads
HOLE_NEIGHBOURS = 5  # "usual size" = median of the nonzero sizes within this many slices
_INPLANE_8_CONNECTIVITY = np.ones((3, 3), dtype=bool)

def _dilate_inplane(mask_2d: np.ndarray, radius: int) -> np.ndarray:
    """Square (Chebyshev) in-plane dilation of a 2D boolean mask by ``radius`` pixels."""
    if radius <= 0:
        return mask_2d.copy()
    from scipy import ndimage

    return ndimage.binary_dilation(mask_2d, structure=_INPLANE_8_CONNECTIVITY, iterations=radius)


def fill_single_slice_gaps(
    mask: np.ndarray,
    *,
    gap_tol: int = DEFAULT_GAP_FILL_TOLERANCE,
    allowed: np.ndarray | None = None,
) -> tuple[np.ndarray, int, list[int]]:
    """Fill a lead missing on one isolated slice when it is present on the slices directly above and below.

    For each interior slice z, candidates are voxels set in BOTH ``dilate(mask[z-1])`` and
    ``dilate(mask[z+1])`` (in-plane, ``gap_tol`` pixels) and not already set. A connected candidate
    region (2D, 8-connected) is filled only when:

    - the lead is genuinely absent there: no predicted voxel within ``max(gap_tol, 1)`` px in slice z
      (otherwise every lead would just get a ``gap_tol`` ring added on each slice);
    - it is reached by exactly one connected component on z-1 and exactly one on z+1, so two nearby
      leads are never bridged.

    ``allowed`` (same shape, bool), e.g. raw CT ≥ 1500 HU, further restricts which voxels may be filled.
    Slices 0 and N-1 are never filled; a two-slice gap or a lead end is never filled (both neighbours
    are required). Predicted voxels are never removed.

    Returns ``(mask uint8, voxels added, sorted slice indices that received voxels)``.
    """
    from scipy import ndimage

    m = np.asarray(mask).astype(bool)
    out = m.copy()
    n = m.shape[0]
    filled_slices: list[int] = []
    if n < 3:
        return out.astype(np.uint8), 0, filled_slices
    gap_tol = max(0, int(gap_tol))
    match_radius = gap_tol
    absent_radius = max(gap_tol, 1)

    # Cheap whole-stack screen: only slices with any candidate get the per-region checks below.
    if gap_tol > 0:
        dilated = ndimage.binary_dilation(
            m, structure=_INPLANE_8_CONNECTIVITY[np.newaxis], iterations=gap_tol
        )
    else:
        dilated = m
    candidates = np.zeros_like(m)
    candidates[1:-1] = dilated[:-2] & dilated[2:] & ~m[1:-1]

    added_total = 0
    for z in np.flatnonzero(candidates.reshape(n, -1).any(axis=1)):
        regions, n_regions = ndimage.label(candidates[z], structure=_INPLANE_8_CONNECTIVITY)
        below, _ = ndimage.label(m[z - 1], structure=_INPLANE_8_CONNECTIVITY)
        above, _ = ndimage.label(m[z + 1], structure=_INPLANE_8_CONNECTIVITY)
        added = np.zeros_like(m[z])
        for r in range(1, n_regions + 1):
            region = regions == r
            if (_dilate_inplane(region, absent_radius) & m[z]).any():
                continue  # lead (partly) present on this slice: not a missing-slice gap
            reach = _dilate_inplane(region, match_radius)
            ids_below = np.unique(below[reach])
            ids_above = np.unique(above[reach])
            if np.count_nonzero(ids_below) != 1 or np.count_nonzero(ids_above) != 1:
                continue  # ambiguous: would merge two leads
            if allowed is not None:
                region &= allowed[z]
            added |= region
        if added.any():
            out[z] |= added
            added_total += int(added.sum())
            filled_slices.append(int(z))
    return out.astype(np.uint8), added_total, filled_slices


def _centroid(points: np.ndarray) -> tuple[float, float]:
    """Mean (j, i) of the (n, 2) integer pixel coordinates (exact: integer sums, one division)."""
    n = len(points)
    return float(points[:, 0].sum()) / n, float(points[:, 1].sum()) / n


def _link_lead_pieces(mask: np.ndarray, spacing, max_gap_mm: float) -> np.ndarray:
    """Label leads (26-connected), joining pieces split by a short gap along K that are roughly in line.

    Piece b continues piece a when b starts ``missing`` >= 0 slices after a ends, the gap is fillable
    (one slice, or ``missing * dk <= max_gap_mm``) and the end centroids are within ``2 + (missing + 1) * dk`` mm
    in-plane. Closest pairs (by missing, then distance, then labels) are joined first; each end joins at most once.
    Returns an int label volume where joined pieces share the smallest-root label of their union.
    """
    from scipy import ndimage

    dk, dj, di = (abs(float(v)) for v in spacing)
    labels, n = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=bool))
    ends = {}
    for c, sl in enumerate(ndimage.find_objects(labels), start=1):
        z0, z1 = sl[0].start, sl[0].stop - 1
        ends[c] = (z0, z1, _centroid(np.argwhere(labels[z0] == c)), _centroid(np.argwhere(labels[z1] == c)))
    pairs = []
    for a in range(1, n + 1):
        for b in range(1, n + 1):
            missing = ends[b][0] - ends[a][1] - 1
            if a == b or missing < 0 or not (missing <= 1 or missing * dk <= max_gap_mm):
                continue
            dy = (ends[a][3][0] - ends[b][2][0]) * dj
            dx = (ends[a][3][1] - ends[b][2][1]) * di
            apart = math.sqrt(dy * dy + dx * dx)
            if apart <= 2.0 + (missing + 1) * dk:  # leads tilt by less than about 45 degrees
                pairs.append((missing, apart, a, b))
    parent = list(range(n + 1))

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    used_top, used_bottom = set(), set()
    for _, _, a, b in sorted(pairs):
        if a not in used_top and b not in used_bottom:
            used_top.add(a)
            used_bottom.add(b)
            parent[find(b)] = find(a)
    return np.array([find(x) for x in range(n + 1)])[labels]


def fill_lead_holes(
    mask: np.ndarray,
    candidates: np.ndarray,
    ct: np.ndarray,
    spacing,
    *,
    min_hu: float = DEFAULT_GAP_FILL_MIN_HU,
    max_gap_mm: float = HOLE_MAX_GAP_MM,
    weak: float = HOLE_WEAK_FRACTION,
    radius_mm: float = HOLE_RADIUS_MM,
) -> tuple[np.ndarray, int, list[int]]:
    """Fill slices where a lead is missing or much too small, between good slices of the same lead.

    ``mask`` (n, h, w) is the thresholded mask, ``candidates`` the looser ``prob > low`` mask, ``ct`` the raw CT
    and ``spacing`` (dk, dj, di) in mm. Per lead (pieces joined across gaps up to ``max_gap_mm``), a slice is good
    when its size is at least ``weak`` x the median nonzero size within ±5 slices; the slices between two good
    slices are holes. In a hole slice, voxels within ``radius_mm`` of the line between the two good slices'
    centroids that are a candidate or CT >= ``min_hu`` are added: candidates first, then brightest, then in
    raster order, up to the size interpolated from the two good slices. Never past a lead's ends; never removes.

    Returns ``(mask uint8, voxels added, sorted slice indices that received voxels)``.
    """
    dk, dj, di = (abs(float(v)) for v in spacing)
    out = np.asarray(mask).astype(bool).copy()
    if not out.any():
        return out.astype(np.uint8), 0, []
    leads = _link_lead_pieces(out, spacing, max_gap_mm)
    n, h, w = out.shape
    r2 = radius_mm * radius_mm
    added_total = 0
    filled = set()
    for c in np.unique(leads)[1:]:
        lead = leads == c
        area = lead.sum(axis=(1, 2))
        present = np.flatnonzero(area)
        if len(present) < HOLE_MIN_SLICES:
            continue
        good = []
        for z in range(present[0], present[-1] + 1):
            near = [int(area[q]) for q in range(max(0, z - HOLE_NEIGHBOURS), min(n, z + HOLE_NEIGHBOURS + 1)) if area[q]]
            if area[z] and area[z] >= weak * float(np.median(near)):
                good.append(z)
        for za, zb in zip(good[:-1], good[1:]):
            missing = zb - za - 1
            if missing < 1 or not (missing == 1 or missing * dk <= max_gap_mm):
                continue
            ca = _centroid(np.argwhere(lead[za]))
            cb = _centroid(np.argwhere(lead[zb]))
            for z in range(za + 1, zb):
                t = (z - za) / (zb - za)
                cj = (1 - t) * ca[0] + t * cb[0]
                ci = (1 - t) * ca[1] + t * cb[1]
                want = math.floor((1 - t) * float(area[za]) + t * float(area[zb]) + 0.5) - int(area[z])
                if want <= 0:
                    continue
                jj, ii = np.mgrid[:h, :w]
                ddj = (jj - cj) * dj
                ddi = (ii - ci) * di
                ok = (ddj * ddj + ddi * ddi <= r2) & ~out[z] & (candidates[z] | (ct[z] >= min_hu))
                pts = np.flatnonzero(ok)
                if not len(pts):
                    continue
                order = np.lexsort((pts, -ct[z].ravel()[pts].astype(np.float64), ~candidates[z].ravel()[pts]))
                take = pts[order[:want]]
                out[z].flat[take] = True
                added_total += len(take)
                filled.add(z)
    return out.astype(np.uint8), added_total, sorted(filled)


def postprocess_probability_stack(
    prob: np.ndarray,
    *,
    threshold: float,
    use_hole_fill: bool = DEFAULT_HOLE_FILL_ENABLED,
    ct: np.ndarray | None = None,
    spacing=None,
    hole_fill_low_threshold: float = DEFAULT_HOLE_FILL_LOW_THRESHOLD,
    hole_fill_min_hu: float = DEFAULT_GAP_FILL_MIN_HU,
    use_gap_fill: bool = True,
    gap_tol: int = DEFAULT_GAP_FILL_TOLERANCE,
    gap_fill_allowed: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Threshold the whole (N, H, W) probability stack, then optional hole fill and gap fill (in that order).

    Hole fill (``fill_lead_holes``) needs the raw ``ct`` stack and ``spacing`` (dk, dj, di); its candidates are
    ``prob > min(hole_fill_low_threshold, threshold)`` or CT >= ``hole_fill_min_hu``.
    With both options off this equals ``postprocess_mask_batch(prob, threshold)``.
    Returns ``(mask uint8, stats)``; stats has the threshold / added voxel counts and the filled slice indices.
    """
    mask = postprocess_mask_batch(prob, threshold)
    stats = {
        "threshold_voxels": int(mask.sum()),
        "hole_fill_added_voxels": 0,
        "hole_fill_slices": [],
        "gap_fill_added_voxels": 0,
        "gap_fill_slices": [],
    }
    if use_hole_fill:
        if ct is None or spacing is None:
            raise ValueError("hole fill needs the raw CT and the voxel spacing (or use_hole_fill=False)")
        candidates = postprocess_mask_batch(prob, min(hole_fill_low_threshold, threshold)).astype(bool)
        mask, added, slices = fill_lead_holes(mask, candidates, ct, spacing, min_hu=hole_fill_min_hu)
        stats["hole_fill_added_voxels"] = added
        stats["hole_fill_slices"] = slices
    if use_gap_fill:
        mask, added, slices = fill_single_slice_gaps(mask, gap_tol=gap_tol, allowed=gap_fill_allowed)
        stats["gap_fill_added_voxels"] = added
        stats["gap_fill_slices"] = slices
    return mask, stats


BATCH_IMAGE_EXTENSIONS = (".nii.gz", ".nii", ".nrrd")
SEGMENTATION_SUFFIX = "_segmentation"
DEFAULT_BATCH_PATTERN = "*CT*"

def format_remaining_time(seconds: float) -> str:
    """Short, rounded duration for progress labels: '<1 min', '~7 min', '~1 h 20 min'."""
    minutes = int(round(max(0.0, seconds) / 60.0))
    if minutes < 1:
        return "<1 min"
    if minutes < 60:
        return f"~{minutes} min"
    return f"~{minutes // 60} h {minutes % 60:02d} min"


def _strip_image_extension(filename: str) -> str | None:
    """``name.nii.gz`` → ``name``; ``None`` if the file is not a supported image type."""
    lower = filename.lower()
    for ext in BATCH_IMAGE_EXTENSIONS:
        if lower.endswith(ext):
            return filename[: -len(ext)]
    return None


def sanitize_output_tag(tag: str) -> str:
    """Make a user-entered output tag filename-safe: spaces → ``_``, only ``[A-Za-z0-9._-]`` kept."""
    tag = re.sub(r"\s+", "_", (tag or "").strip())
    return re.sub(r"[^A-Za-z0-9._-]", "", tag).strip("._-")


def batch_mask_path(ct_path: str, tag: str = "") -> str:
    """Mask file saved next to its CT: ``<dir>/<ct name>[_<tag>]_segmentation.nii.gz``.

    The optional ``tag`` (e.g. ``fold1``) keeps runs with different settings from overwriting each other.
    The name always ends in ``_segmentation`` so ``find_batch_ct_files`` never treats it as a CT.
    """
    base = _strip_image_extension(os.path.basename(ct_path)) or os.path.basename(ct_path)
    tag = sanitize_output_tag(tag)
    middle = f"_{tag}" if tag else ""
    return os.path.join(os.path.dirname(ct_path), f"{base}{middle}{SEGMENTATION_SUFFIX}.nii.gz")


def find_batch_ct_files(folder: str, pattern: str = DEFAULT_BATCH_PATTERN) -> list[str]:
    """Image files under ``folder`` (recursive, sorted) whose filename matches ``pattern``.

    Matching is case-insensitive shell-style (``*CT*``). Hidden files/folders, masks LeadSeg wrote
    (``*_segmentation.*``, any case) and other segmentation files (``*.seg.nrrd`` etc.) are skipped, so re-running
    a batch never segments its own output or a saved segmentation.
    """
    pattern = (pattern or "").strip().lower() or "*"
    found = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(files):
            if name.startswith("."):
                continue
            base = _strip_image_extension(name)
            if base is None or base.lower().endswith((SEGMENTATION_SUFFIX, ".seg")):
                continue
            if fnmatch.fnmatchcase(name.lower(), pattern):
                found.append(os.path.join(root, name))
    return found

LEAD_MODELS = {"Medtronic 3389 / 3387": 1.27, "Medtronic SenSight": 1.36, "Boston Scientific Vercise": 1.30, "Abbott Infinity": 1.27}
LEAD_MODEL_CUSTOM = "Custom"
DEFAULT_LEAD_MODEL = "Medtronic 3389 / 3387"
LEAD_MODEL_SUFFIX = "_leadmodel"

def fit_lead_centerlines(
    mask: np.ndarray,
    ct: np.ndarray,
    spacing_kji: tuple[float, float, float],
    *,
    tip_at_max_k: bool = True,
    degree: int = 3,
    min_voxels: int = 200,
    end_trim_mm: float = 1.5,
) -> list[dict]:
    """Fit a centre line and tip to each lead in a (K, J, I) segmentation mask.

    Per lead (26-connected component of at least ``min_voxels``): the mask centroid on every K slice, a
    polynomial x(z), y(z) of ``degree`` through them in mm (slices within ``end_trim_mm`` of either end are left
    out: they cut the tilted lead end and pull the centroid sideways), and the tip where the CT along that line
    falls to half-way between metal and brain, searching from outside the lead inwards (gaps between contacts
    and streak artefacts inside the lead also dip below half-way). ``tip_at_max_k`` says which end of K is the
    deep (inferior) end. Returns dicts with polynomials ``py``/``px`` (mm vs z in mm), ``z_top``, ``z_tip``,
    ``rms_mm`` (centroid scatter about the fit) and ``n_slices``.
    """
    from scipy import ndimage

    dk, dj, di = (float(v) for v in spacing_kji)
    labels, n = ndimage.label(mask > 0, structure=np.ones((3, 3, 3), dtype=bool))
    leads = []
    for c, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        comp = labels[sl] == c
        if comp.sum() < min_voxels:
            continue
        ks, jj, ii = np.nonzero(comp)
        ks = ks + sl[0].start
        order = np.unique(ks)
        counts = np.bincount(ks - order[0])
        cj = np.bincount(ks - order[0], weights=jj + sl[1].start) / np.maximum(counts, 1)
        ci = np.bincount(ks - order[0], weights=ii + sl[2].start) / np.maximum(counts, 1)
        zz = order * dk
        yy, xx = cj[order - order[0]] * dj, ci[order - order[0]] * di
        core = (zz > zz.min() + end_trim_mm) & (zz < zz.max() - end_trim_mm)
        if core.sum() < degree + 3:
            continue
        py, px = np.polyfit(zz[core], yy[core], degree), np.polyfit(zz[core], xx[core], degree)
        rms = float(np.sqrt(np.mean((np.polyval(py, zz[core]) - yy[core]) ** 2 + (np.polyval(px, zz[core]) - xx[core]) ** 2)))
        # Tip: CT profile along the fitted line around the deep end (t > 0 = beyond the mask end).
        z_end, z_top, sign = (zz.max(), zz.min(), 1.0) if tip_at_max_k else (zz.min(), zz.max(), -1.0)
        t = np.arange(-10.0, 10.0, 0.05)
        zs = z_end + sign * t
        ok = (zs >= 0) & (zs <= (ct.shape[0] - 1) * dk)
        t, zs = t[ok], zs[ok]
        prof = ndimage.map_coordinates(ct, [zs / dk, np.polyval(py, zs) / dj, np.polyval(px, zs) / di], order=1, mode="nearest")
        inside = (t > -10) & (t < -1)
        plateau = float(np.percentile(prof[inside], 90)) if inside.any() else float(prof.max())
        bg = float(np.median(prof[t > 4])) if (t > 4).any() else 40.0
        half = (plateau + bg) / 2.0
        above = np.nonzero((t < 5) & (prof >= half))[0]
        t_tip = float(t[above].max()) if len(above) else 0.0
        leads.append(dict(py=py, px=px, z_top=float(z_top), z_tip=float(z_end + sign * t_tip), rms_mm=rms,
                          n_slices=int(len(order)), metal_hu=plateau, brain_hu=bg))
    return leads


def rasterize_lead_model(
    shape: tuple[int, int, int], spacing_kji: tuple[float, float, float], leads: list[dict], diameter_mm: float
) -> np.ndarray:
    """(K, J, I) uint8 mask of tubes of ``diameter_mm`` along each fitted centre line, from its top to its tip."""
    from scipy.spatial import cKDTree

    sp = np.asarray(spacing_kji, dtype=float)
    out = np.zeros(shape, dtype=np.uint8)
    radius = diameter_mm / 2.0
    for lead in leads:
        z0, z1 = sorted((lead["z_top"], lead["z_tip"]))
        zs = np.arange(z0, z1 + 1e-9, 0.05)
        pts = np.stack([zs, np.polyval(lead["py"], zs), np.polyval(lead["px"], zs)], axis=1)
        lo = np.maximum(np.floor(pts.min(0) / sp) - 2, 0).astype(int)
        hi = np.minimum(np.ceil(pts.max(0) / sp) + 3, shape).astype(int)
        if np.any(hi <= lo):
            continue
        grid = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3)
        dist, _ = cKDTree(pts).query(grid * sp)
        sel = grid[dist <= radius]
        out[sel[:, 0], sel[:, 1], sel[:, 2]] = 1
    return out


def lead_model_path(mask_path: str) -> str:
    """``<x>_segmentation.nii.gz`` → ``<x>_leadmodel_segmentation.nii.gz`` (still skipped by batch discovery)."""
    base = _strip_image_extension(os.path.basename(mask_path)) or os.path.basename(mask_path)
    if base.lower().endswith(SEGMENTATION_SUFFIX):
        base = base[: -len(SEGMENTATION_SUFFIX)]
    return os.path.join(os.path.dirname(mask_path), f"{base}{LEAD_MODEL_SUFFIX}{SEGMENTATION_SUFFIX}.nii.gz")


def unet_class():
    """The U-Net class (inside a function so that importing this module doesn't need torch)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class UNet(nn.Module):
        """Same architecture used during training."""

        def __init__(self, in_channels=1, out_channels=1, features=None):
            super().__init__()
            if features is None:
                features = [64, 128, 256, 512]
            self.encoder = nn.ModuleList()
            self.decoder = nn.ModuleList()
            for feature in features:
                self.encoder.append(self._conv_block(in_channels, feature))
                in_channels = feature
            self.bottleneck = self._conv_block(features[-1], features[-1] * 2)
            for feature in reversed(features):
                self.decoder.append(nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2))
                self.decoder.append(self._conv_block(feature * 2, feature))
            self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

        def forward(self, x):
            skip_connections = []
            for layer in self.encoder:
                x = layer(x)
                skip_connections.append(x)
                x = F.max_pool2d(x, kernel_size=2, stride=2)
            x = self.bottleneck(x)
            skip_connections = skip_connections[::-1]
            for i in range(0, len(self.decoder), 2):
                x = self.decoder[i](x)
                skip = skip_connections[i // 2]
                if x.shape != skip.shape:
                    x = F.interpolate(x, size=skip.shape[2:])
                x = torch.cat((skip, x), dim=1)
                x = self.decoder[i + 1](x)
            return self.final_conv(x)

        def _conv_block(self, in_channels, out_channels):
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.ReLU(inplace=True),
            )

    return UNet


def load_state_dict(path: Path) -> dict:
    """Load a checkpoint, unwrapping ``network_weights`` / ``state_dict`` and any ``module.`` prefix."""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)  # tensors only: never runs code from the file
    if isinstance(state, dict) and isinstance(state.get("network_weights"), dict):
        state = state["network_weights"]
    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    return {k.removeprefix("module."): v for k, v in state.items()}


def load_model(fold: int):
    model = unet_class()(in_channels=1, out_channels=1)
    model.load_state_dict(load_state_dict(WEIGHTS_DIR / f"model_{fold}.pth"))
    return model.eval()
