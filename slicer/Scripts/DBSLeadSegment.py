import logging
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import contextlib
import fnmatch
try:  # only the stand-alone PyTorch pipeline needs it; in a LeadSeg zip the LeadSeg engine segments
    import torch
except ImportError:
    torch = None
from collections.abc import Callable
from typing import Annotated
import numpy as np
import qt
import vtk
import slicer
from slicer import vtkMRMLLabelMapVolumeNode, vtkMRMLScalarVolumeNode
from slicer.i18n import tr as _
from slicer.i18n import translate
from slicer.parameterNodeWrapper import Choice, WithinRange, parameterNodeWrapper
from slicer.ScriptedLoadableModule import *
from slicer.util import VTKObservationMixin

# Optional: set both for fixed global z-score in slice mode (default matches training: per-slice).
DBS_LEAD_GLOBAL_ZSCORE_MEAN: float | None = None
DBS_LEAD_GLOBAL_ZSCORE_STD: float | None = None
_DEFAULT_INFERENCE_BATCH_SIZE = 16
# Operating point selected during model evaluation (training-side FIXED_THRESHOLD).
DEFAULT_PROBABILITY_THRESHOLD = 0.99999398
# Decimals shown by the threshold slider/spin box; must cover DEFAULT_PROBABILITY_THRESHOLD in full.
PROBABILITY_THRESHOLD_DECIMALS = 8
# Fold checkpoints shipped under Resources/Models, named model_1.pth ... model_5.pth.
FOLD_CHECKPOINT_TEMPLATE = "model_{fold}.pth"
# Which folds the ensemble averages (mirrors ENSEMBLE_FOLDS in the training/eval script). Drop a
# fold number here to exclude it from the mean without removing its checkpoint from the folder.
ENSEMBLE_FOLDS = (1, 2, 3, 4, 5)
ENSEMBLE_FOLD_CHECKPOINTS = tuple(FOLD_CHECKPOINT_TEMPLATE.format(fold=f) for f in ENSEMBLE_FOLDS)
ENSEMBLE_MODEL_LABEL = "Ensemble (folds " + "+".join(str(f) for f in ENSEMBLE_FOLDS) + ")"
# Deskulling, as in the LeadSeg web app: Brainchop's MindGrab brain mask (the native program the LeadSeg command line
# uses, shipped in Resources/MindGrab/<system>/); every voxel outside it becomes air. Fewer than MIN_BRAIN_CM3 of brain
# means MindGrab found no brain (wrong image).
MINDGRAB_AIR_HU = -1024.0
MIN_BRAIN_CM3 = 300.0
# Training slices were cut with nibabel as data[:, :, k] -> rows = i, cols = j. Slicer arrays are (K, J, I), so each
# stack slice is (J, I): the transpose. Verified 2026-11-19 against the server's .npy slices for sub-DBS01 (exact
# match after transposing). run_batched_inference transposes each slice into model orientation and the
# probabilities back, so everything outside inference stays in Slicer's (J, I) orientation.
MODEL_INPUT_TRANSPOSED = True

def get_inference_batch_size() -> int:
    raw = os.environ.get("DBSLEAD_INFERENCE_BATCH_SIZE", "").strip()
    if raw:
        try:
            v = int(raw)
            return max(1, min(v, 512))
        except ValueError:
            pass
    return _DEFAULT_INFERENCE_BATCH_SIZE


def get_ensemble_batch_size() -> int:
    raw = os.environ.get("DBSLEAD_ENSEMBLE_BATCH_SIZE", "").strip()
    if raw:
        try:
            v = int(raw)
            return max(1, min(v, 512))
        except ValueError:
            pass
    return get_inference_batch_size()


def _device_usable(device) -> bool:
    """Whether ``device`` can actually run a kernel, not merely whether torch reports it present.

    ``torch.cuda.is_available()`` is true for any visible GPU, including one whose compute
    capability the installed torch was not built for (e.g. a Pascal sm_61 card against a cu128+
    wheel). Such a device only fails at the first kernel launch, which would otherwise surface as
    ``cudaErrorNoKernelImageForDevice`` partway through a segmentation run. A tiny allocation plus a
    synchronising op here turns that into a clean fallback.
    """
    try:
        probe = torch.zeros(8, device=device)
        (probe + 1).sum().item()  # .item() forces a sync, so a bad kernel launch raises here
        return True
    except Exception as exc:
        logging.warning("DBSLeadSegment: device '%s' is present but unusable (%s).", device.type, exc)
        return False


def get_device():
    """Pick inference device: CUDA, Apple MPS, or CPU.

    ``DBSLEAD_DEVICE`` (``cuda``/``mps``/``cpu``) overrides the automatic choice and is taken at
    face value; the automatic path only picks an accelerator that passes ``_device_usable``.
    """
    forced = os.environ.get("DBSLEAD_DEVICE", "").strip().lower()
    if forced in ("cpu", "cuda", "mps"):
        return torch.device(forced)
    if torch.cuda.is_available() and _device_usable(torch.device("cuda")):
        return torch.device("cuda")
    mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if mps_ok and _device_usable(torch.device("mps")):
        return torch.device("mps")
    return torch.device("cpu")


def get_device_label(device) -> str:
    if device.type == "cuda":
        try:
            return f"cuda:{torch.cuda.current_device()} ({torch.cuda.get_device_name(0)})"
        except Exception:
            return "cuda"
    if device.type == "mps":
        return "mps (Apple Silicon)"
    return "cpu"


def _module_script_path() -> str:
    try:
        return os.path.abspath(slicer.util.getModule("DBSLeadSegment").path)
    except Exception:
        return os.path.abspath(__file__)


def find_mindgrab() -> str | None:
    """Brainchop's native MindGrab program for this computer (Resources/MindGrab/<system>/), or None."""
    system = {"darwin": "darwin", "linux": "linux", "win32": "win32"}.get(sys.platform, sys.platform)
    machine = os.uname().machine if hasattr(os, "uname") else os.environ.get("PROCESSOR_ARCHITECTURE", "")
    arch = "arm64" if machine.lower() in ("arm64", "aarch64") else "x64"
    exe = "brainchop-mindgrab.exe" if sys.platform == "win32" else "brainchop-mindgrab"
    path = os.path.join(os.path.dirname(_module_script_path()), "Resources", "MindGrab", f"{system}-{arch}", exe)
    return path if os.path.isfile(path) else None


def mindgrab_backend(device) -> str:
    """MindGrab follows the segmentation device, as in the LeadSeg command line: CUDA → cuda, Apple GPU → metal
    (both fp16), else the CPU (exact fp32). Only the lead segmentation must be fp32."""
    return {"cuda": "cuda", "mps": "metal"}.get(device.type, "cpu")


def run_mindgrab(ct_path: str, work_dir: str, backend: str, log: Callable[[str], None]) -> str:
    """Run native MindGrab on a CT file (Hounsfield units); returns the path of its brain mask (same grid as the CT).
    The program is copied to ``work_dir`` first (downloads and network shares may drop its executable bit).
    A GPU backend that fails falls back to the CPU."""
    exe = find_mindgrab()
    if not exe:
        raise RuntimeError(
            "MindGrab is not available for this computer (Resources/MindGrab has Mac arm64, Linux x64 and Windows x64). "
            "Untick 'Remove skull (MindGrab)' and open a CT that is already deskulled."
        )
    local = os.path.join(work_dir, os.path.basename(exe))
    shutil.copyfile(exe, local)
    os.chmod(local, 0o755)
    if sys.platform == "darwin":
        subprocess.run(["xattr", "-d", "com.apple.quarantine", local], capture_output=True)
    mask_path = os.path.join(work_dir, "mask.nii")
    for attempt in ([backend, "cpu"] if backend != "cpu" else ["cpu"]):
        args = [local, ct_path, "--ct", "--no-turbo", "-backend", attempt, "--mask", mask_path,
                "-o", os.path.join(work_dir, "out.nii")]
        if attempt == "cpu":
            args += ["-cpu", str(os.cpu_count() or 4)]
        r = run_keeping_ui_responsive(lambda post, args=args: subprocess.run(args, capture_output=True, text=True))
        if r.returncode == 0 and os.path.isfile(mask_path):
            return mask_path
        error = (r.stderr or r.stdout or f"exit {r.returncode}").strip().splitlines()[-2:]
        log(f"MindGrab ({attempt}) failed: {' '.join(error)}")
    raise RuntimeError("MindGrab could not remove the skull from this CT (see the log).")


def default_model_filename() -> str:
    """Default entry for the model combo when none is selected: fold 1 (model_1.pth), as in the LeadSeg web app and
    command line; else the first entry found."""
    model_files = discover_model_files()
    if not model_files:
        raise FileNotFoundError(f"No model entries found under {models_directory()}. Reinstall the extension.")
    fold1 = FOLD_CHECKPOINT_TEMPLATE.format(fold=1)
    return fold1 if fold1 in model_files else model_files[0]


def _models_directory_candidates() -> list[str]:
    candidates: list[str] = []
    env_dir = os.environ.get("DBSLEAD_MODELS_DIR", "").strip()
    if env_dir:
        candidates.append(os.path.normpath(env_dir))
    try:
        candidates.append(
            os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "Resources", "Models"))
        )
    except Exception:
        pass
    try:
        module_path = slicer.util.getModule("DBSLeadSegment").path
        if module_path:
            candidates.append(
                os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(module_path)), "Resources", "Models"))
            )
    except Exception:
        pass
    candidates.append(os.path.normpath(os.path.join(os.path.dirname(_module_script_path()), "Resources", "Models")))
    unique: list[str] = []
    for path in candidates:
        if path not in unique:
            unique.append(path)
    return unique


def _count_pth_files(directory: str) -> int:
    if not os.path.isdir(directory):
        return 0
    return sum(1 for name in os.listdir(directory) if name.lower().endswith(".pth"))


def models_directory() -> str:
    """Return the Models folder that actually contains checkpoints (prefer most .pth files)."""
    candidates = _models_directory_candidates()
    best_path = ""
    best_count = 0
    for path in candidates:
        count = _count_pth_files(path)
        if count > best_count:
            best_count = count
            best_path = path
    if best_path:
        return best_path
    for path in candidates:
        if os.path.isdir(path):
            return path
    return os.path.normpath(os.path.join(os.path.dirname(_module_script_path()), "Resources", "Models"))


def engine_model_entries(script: str) -> list[str]:
    """Model selector entries for the LeadSeg engine: the ensemble and each fold whose ONNX model is in its models/
    folder (named like the .pth checkpoints, model_<fold>.pth, so the rest of the module needs no change)."""
    root = os.path.dirname(os.path.dirname(script))
    for models in (os.path.join(root, "models"), os.path.join(os.path.dirname(root), "models")):
        if os.path.isfile(os.path.join(models, "manifest.json")):
            folds = [f for f in range(1, 6) if os.path.isfile(os.path.join(models, f"fold{f}.fp32.onnx"))]
            entries = [ENSEMBLE_MODEL_LABEL] if all(f in folds for f in ENSEMBLE_FOLDS) else []
            return entries + [FOLD_CHECKPOINT_TEMPLATE.format(fold=f) for f in folds]
    return []


def fold_of(model_filename: str) -> int:
    m = re.search(r"(\d+)", model_filename or "")
    if not m:
        raise ValueError(f"Not a fold model: {model_filename}")
    return int(m.group(1))


def discover_model_files() -> list[str]:
    """Return sorted list of model selector entries (ensemble label + bundled .pth files, or the LeadSeg engine's
    ONNX folds when this module runs from a LeadSeg zip)."""
    script = find_leadseg_script()
    if script:
        return engine_model_entries(script)
    model_dir = models_directory()
    if not os.path.isdir(model_dir):
        return []
    entries: list[str] = []
    if ensemble_available():
        entries.append(ENSEMBLE_MODEL_LABEL)
    entries.extend(sorted(f for f in os.listdir(model_dir) if f.lower().endswith(".pth")))
    return entries


def is_ensemble_selection(model_filename: str) -> bool:
    return (model_filename or "").strip() == ENSEMBLE_MODEL_LABEL


def ensemble_available() -> bool:
    model_dir = models_directory()
    return all(os.path.isfile(os.path.join(model_dir, name)) for name in ENSEMBLE_FOLD_CHECKPOINTS)


def resolve_ensemble_weights_paths() -> list[str]:
    """Resolve fold ensemble checkpoints to absolute paths."""
    if not ensemble_available():
        missing = [
            name
            for name in ENSEMBLE_FOLD_CHECKPOINTS
            if not os.path.isfile(os.path.join(models_directory(), name))
        ]
        raise FileNotFoundError(
            f"Ensemble requires all fold checkpoints under Resources/Models. Missing: {', '.join(missing)}"
        )
    return [resolve_model_weights_path(name) for name in ENSEMBLE_FOLD_CHECKPOINTS]


def resolve_model_weights_path(model_filename: str) -> str:
    """Resolve a selected model filename to absolute path and validate existence."""
    model_dir = models_directory()
    model_path = os.path.join(model_dir, model_filename)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Selected model weights not found: {model_path}")
    return model_path


def model_default_preprocessing(model_filename: str) -> bool:
    """Return the training-matched preprocessing default (HU window + per-slice z-score) for a model."""
    return True


def volume_slices_to_stack(vol: np.ndarray, slice_axis: int) -> np.ndarray:
    """Move slice axis to leading dimension: (N, H, W) float32."""
    if slice_axis < 0 or slice_axis > 2:
        raise ValueError("slice_axis must be 0, 1, or 2")
    return np.moveaxis(vol.astype(np.float32, copy=False), slice_axis, 0)


def stack_predictions_to_volume(
    masks: np.ndarray, original_shape: tuple[int, int, int], slice_axis: int
) -> np.ndarray:
    out = np.moveaxis(masks, 0, slice_axis)
    if out.shape != original_shape:
        raise RuntimeError(
            f"Mask shape {out.shape} does not match volume shape {original_shape} (slice_axis={slice_axis})."
        )
    return out


# ---- Orientation. The model was trained on CTs stored LAS (array axes I, J, K pointing Left, Anterior, Superior:
# axial slices along K). A CT stored another way (e.g. sagittally, PSR) is reordered to LAS before inference and the
# results are put back. Only the voxel order changes (no interpolation), so it is lossless and exactly undone.
# Same as src/pipeline/orient.js in the LeadSeg web app.
_LAS_SIGN = (-1, 1, 1)
_AXIS_LETTERS = (("L", "R"), ("P", "A"), ("I", "S"))


def ijk_axis_directions(ijk_to_ras) -> list[tuple[int, int]] | None:
    """For IJK axes 0, 1, 2: (RAS axis it is closest to, sign), like nibabel's io_orientation. None if degenerate."""
    m = np.asarray(ijk_to_ras, dtype=float)[:3, :3]
    norms = np.linalg.norm(m, axis=0)
    if not np.all(norms > 0):
        return None
    out: list = [None, None, None]
    used: set = set()
    for a in sorted(range(3), key=lambda a: -np.abs(m[:, a]).max() / norms[a]):  # clearest axes first
        free = [w for w in range(3) if w not in used]
        w = max(free, key=lambda w: abs(m[w, a]))
        if m[w, a] == 0:
            return None
        used.add(w)
        out[a] = (w, 1 if m[w, a] > 0 else -1)
    return out


def orientation_code(ijk_to_ras) -> str:
    """Orientation of the stored array, e.g. 'LAS' or 'PSR' ('?' if degenerate)."""
    d = ijk_axis_directions(ijk_to_ras)
    return "".join(_AXIS_LETTERS[w][s > 0] for w, s in d) if d else "?"


class LasReorder:
    """The reordering of a (K, J, I) Slicer array, whose IJK-to-RAS matrix is ``ijk_to_ras``, to LAS and back.

    ``LasReorder.plan(m)`` is None when the array is already LAS (or has no usable orientation).
    """

    def __init__(self, dirs, ijk_to_ras):
        self.source = "".join(_AXIS_LETTERS[w][s > 0] for w, s in dirs)
        # IJK axis a goes to LAS IJK axis w; numpy axes are reversed (K, J, I)
        self.axes = tuple(2 - next(a for a, (w, _s) in enumerate(dirs) if w == 2 - n) for n in range(3))
        self.flip = tuple(2 - w for w, s in dirs if s != _LAS_SIGN[w])  # numpy axes of the LAS array to flip
        m = np.asarray(ijk_to_ras, dtype=float)[:3, :3]
        las = np.zeros((3, 3))
        for a, (w, s) in enumerate(dirs):
            las[:, w] = m[:, a] * (1 if s == _LAS_SIGN[w] else -1)
        self.las_ijk_to_ras = las  # 3x3 IJK-to-RAS of the LAS array (directions and spacing)

    @classmethod
    def plan(cls, ijk_to_ras):
        dirs = ijk_axis_directions(ijk_to_ras)
        if dirs is None or all(w == a and s == _LAS_SIGN[w] for a, (w, s) in enumerate(dirs)):
            return None
        return cls(dirs, ijk_to_ras)

    def spacing_kji(self) -> tuple[float, float, float]:
        """Voxel size (mm) of the LAS array along its numpy axes (K, J, I)."""
        return tuple(float(v) for v in np.linalg.norm(self.las_ijk_to_ras, axis=0)[::-1])

    def to_las(self, arr: np.ndarray) -> np.ndarray:
        out = np.transpose(arr, self.axes)
        return np.ascontiguousarray(np.flip(out, self.flip) if self.flip else out)

    def to_stored(self, arr: np.ndarray) -> np.ndarray:
        out = np.flip(arr, self.flip) if self.flip else arr
        return np.ascontiguousarray(np.transpose(out, np.argsort(self.axes)))


def ijk_to_ras_of(node) -> np.ndarray:
    m = vtk.vtkMatrix4x4()
    node.GetIJKToRASMatrix(m)
    return np.array([[m.GetElement(r, c) for c in range(4)] for r in range(4)])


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


def _forward_batch_probs(model, t_batch: "torch.Tensor") -> "torch.Tensor":
    """Run model on (B, 1, H, W); return (B, H, W) sigmoid probabilities."""
    return torch.sigmoid(model(t_batch)).squeeze(1)


def parallel_ensemble_inference_enabled(device) -> bool:
    """Whether to run ensemble fold forwards concurrently (CUDA streams; off by default on MPS/CPU)."""
    raw = os.environ.get("DBSLEAD_PARALLEL_ENSEMBLE", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return device.type == "cuda"
    return device.type == "cuda"


def _ensemble_mean_probs(
    models: list, t_batch: "torch.Tensor", device, *, parallel: bool
) -> "torch.Tensor":
    """Mean sigmoid probability across ``models`` for one batch.

    Ensemble = mean over the configured folds, accumulated in place rather than stacking all folds
    into a second full-size array just to average it.
    """
    n_models = len(models)
    if n_models == 1:
        return _forward_batch_probs(models[0], t_batch)

    # (B, H, W) accumulator: _forward_batch_probs squeezes the channel dim off (B, 1, H, W).
    prob_sum = torch.zeros(
        (t_batch.shape[0], *t_batch.shape[2:]), dtype=torch.float32, device=t_batch.device
    )

    if parallel and device.type == "cuda":
        current = torch.cuda.current_stream(device)
        streams = [torch.cuda.Stream(device=device) for _ in models]
        probs: list[torch.Tensor | None] = [None] * n_models
        for i, model in enumerate(models):
            stream = streams[i]
            # t_batch was copied to the GPU on the current stream: don't read it before that finishes.
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                probs[i] = _forward_batch_probs(model, t_batch)
            # Cross-stream use: keep the caching allocator from recycling t_batch while side streams
            # still read it, and each fold's output (allocated on its side stream) while the current
            # stream sums it below.
            t_batch.record_stream(stream)
            probs[i].record_stream(current)
        for stream in streams:
            current.wait_stream(stream)
        for prob in probs:
            prob_sum += prob
        return prob_sum.div_(n_models)

    for model in models:
        prob_sum += _forward_batch_probs(model, t_batch)
    return prob_sum.div_(n_models)


def preprocess_slice(image: np.ndarray, apply_ct_windowing: bool = True, apply_slice_zscore: bool = True) -> np.ndarray:
    """Training-matched preprocessing with optional CT windowing and per-slice z-score."""
    b = preprocess_slice_batch(
        image[np.newaxis, ...],
        apply_ct_windowing=apply_ct_windowing,
        apply_slice_zscore=apply_slice_zscore,
    )
    return b[0]


def postprocess_mask(probability_map: np.ndarray, threshold: float) -> np.ndarray:
    """Training-matched mask post-processing: clip to [0,1], then binarize at threshold."""
    clipped = np.clip(probability_map, 0.0, 1.0)
    return (clipped > threshold).astype(np.uint8)


# ---- 3D post-processing on the (N, H, W) probability / mask stack (axis 0 = slice_axis) ----
DEFAULT_GAP_FILL_TOLERANCE = 1  # in-plane pixels; 0 = lead must overlap exactly on z-1 and z+1
DEFAULT_GAP_FILL_MIN_HU = 1500.0  # filled voxels must be at least this bright in the raw CT (metal)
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



# ---- Keep Slicer responsive during long computations ----


def run_keeping_ui_responsive(work: Callable, poll_interval: float = 0.05):
    """Run ``work(post)`` on a worker thread while the main thread keeps Slicer's UI alive.

    Long numpy / torch / SimpleITK calls on Slicer's main thread freeze the window (macOS shows the
    spinning wheel). ``work`` must not touch Qt widgets or MRML nodes; instead it calls
    ``post(callback)`` to have ``callback()`` run on the main thread (progress bar, log). Exceptions raised
    in ``work`` are re-raised here. Without a running Slicer app it simply runs ``work`` inline.
    """
    app = getattr(slicer, "app", None)
    if app is None or not hasattr(app, "processEvents"):
        return work(lambda callback: callback())

    pending: queue.Queue = queue.Queue()

    def drain() -> None:
        while True:
            try:
                callback = pending.get_nowait()
            except queue.Empty:
                return
            callback()

    box: dict = {}

    def target() -> None:
        try:
            box["value"] = work(pending.put)
        except BaseException as e:  # re-raised on the main thread below
            box["error"] = e

    worker = threading.Thread(target=target, name="DBSLeadSegment-worker", daemon=True)
    worker.start()
    while worker.is_alive():
        worker.join(poll_interval)
        drain()
        app.processEvents()
    drain()
    if "error" in box:
        raise box["error"]
    return box.get("value")


# ---- Batch (folder) mode ----
BATCH_IMAGE_EXTENSIONS = (".nii.gz", ".nii", ".nrrd")
# Mask suffix shared with single-CT mode (see DBSLeadSegmentWidget._default_output_mask_name).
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


def single_mask_path(ct_path: str, mask_name: str) -> str:
    """Single-CT mask file next to its CT: ``<dir>/<output name>.nii.gz`` (default name = batch mode's).

    The name is made filename-safe and always ends in ``_segmentation`` so a later batch run over the same
    folder never mistakes it for a CT.
    """
    name = sanitize_output_tag(mask_name)
    if not name:
        return batch_mask_path(ct_path)
    if not name.lower().endswith(SEGMENTATION_SUFFIX):
        name += SEGMENTATION_SUFFIX
    return os.path.join(os.path.dirname(ct_path), f"{name}.nii.gz")


def volume_file_path(volume_node) -> str:
    """File the volume was loaded from ("" if it has none on disk, e.g. created in Slicer)."""
    storage = volume_node.GetStorageNode() if volume_node is not None else None
    path = storage.GetFileName() if storage is not None else ""
    return path if path and os.path.isfile(path) else ""


def find_batch_ct_files(folder: str, pattern: str = DEFAULT_BATCH_PATTERN) -> list[str]:
    """Image files under ``folder`` (recursive, sorted) whose filename matches ``pattern``.

    Matching is case-insensitive shell-style (``*CT*``). Hidden files/folders, masks this module wrote
    (``*_segmentation.*``, any case) and Segment Editor files (``*.seg.nrrd`` etc.) are skipped, so re-running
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


# ---- Optional true-size lead model (Settings → Lead Model) ----
# Real lead diameters (mm); the CT "blooms" metal to roughly twice this. Check against the spec sheet if critical.
LEAD_MODELS = {"Medtronic 3389 / 3387": 1.27, "Medtronic SenSight": 1.36, "Boston Scientific Vercise": 1.30, "Abbott Infinity": 1.27}
LEAD_MODEL_CUSTOM = "Custom"
LEAD_MODEL_CHOICES = [*LEAD_MODELS, LEAD_MODEL_CUSTOM]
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


# Node attributes linking a batch mask to its files (used by "Save edited masks").
MASK_PATH_ATTRIBUTE = "DBSLeadSegment.maskPath"
MASK_REFERENCE_ATTRIBUTE = "DBSLeadSegment.referencePath"


def save_mask_like_reference(mask_node, mask_path: str, reference_path: str) -> None:
    """Write ``mask_node`` to ``mask_path`` on the exact voxel grid/header of the image file ``reference_path``.

    Slicer can reorder voxel axes on load (e.g. reverse the slice order of a NIfTI), so saving the node
    directly yields a file that is physically correct but has a different header/voxel order than the CT.
    Tools such as ITK-SNAP then ignore the mask header and misplace it. Resampling onto the reference grid
    with nearest neighbour is exact here (the grids coincide; only axis order/direction differ).
    """
    import sitkUtils

    # Pulling from the MRML node must happen on the main thread; resample + compressed write can run on a
    # worker thread (see run_keeping_ui_responsive) and is the slow part.
    mask_img = sitkUtils.PullVolumeFromSlicer(mask_node)
    run_keeping_ui_responsive(lambda post: write_mask_like_reference(mask_img, mask_path, reference_path))


def write_mask_like_reference(mask_img, mask_path: str, reference_path: str) -> None:
    """SimpleITK-only half of ``save_mask_like_reference`` (no Slicer calls, thread-safe)."""
    import SimpleITK as sitk

    info = sitk.ImageFileReader()
    info.SetFileName(reference_path)
    info.ReadImageInformation()
    out = sitk.Resample(
        mask_img,
        info.GetSize(),
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        info.GetOrigin(),
        info.GetSpacing(),
        info.GetDirection(),
        0,
        sitk.sitkUInt8,
    )
    sitk.WriteImage(out, mask_path, True)  # True = compress (.nii.gz)


# ---- The LeadSeg engine. In the LeadSeg zip this module is <zip>/Slicer/DBSLeadSegment.py and segments through the
# zip's command line (<zip>/CommandLine/tools/leadseg.mjs, Node.js 20+): the same engine, ONNX models, MindGrab and
# post-processing as the web app, so the masks are identical. Without it (e.g. a stand-alone extension) the module uses
# its own PyTorch pipeline below. LEADSEG_ROOT or the setting below can point at a LeadSeg zip folder or repo.
LEADSEG_ROOT_SETTING = "DBSLeadSegment/leadsegRoot"
LEADSEG_DEVICE_SETTING = "DBSLeadSegment/engineDevice"  # cpu | webgpu | cuda; default: webgpu on a Mac, else cpu
LEADSEG_MIN_NODE = 20


def _setting(key: str) -> str:
    try:
        return str(qt.QSettings().value(key) or "").strip()
    except Exception:
        return ""


def find_leadseg_script() -> str | None:
    """leadseg.mjs of the LeadSeg zip around this module, or of LEADSEG_ROOT / the setting; None if there is none."""
    here = os.path.dirname(_module_script_path())
    roots = [os.environ.get("LEADSEG_ROOT", ""), _setting(LEADSEG_ROOT_SETTING),
             os.path.dirname(here),  # <zip>/Slicer/DBSLeadSegment.py
             os.path.dirname(os.path.dirname(here))]  # <repo>/slicer/Scripts/DBSLeadSegment.py
    for root in roots:
        for rel in (("CommandLine", "tools", "leadseg.mjs"), ("tools", "leadseg.mjs")):  # a LeadSeg zip, or the repo
            path = os.path.join(root, *rel) if root else ""
            if path and os.path.isfile(path):
                return os.path.abspath(path)
    return None


def _clean_environment() -> dict:
    """Slicer's startup environment, without the library paths Slicer adds for itself (they can break Node)."""
    try:
        env = dict(slicer.util.startupEnvironment())
    except Exception:
        env = dict(os.environ)
    for key in ("PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH"):
        env.pop(key, None)
    return env


def find_node() -> tuple[str | None, str]:
    """(path to Node.js 20+, its version) or (None, why not). Slicer started from the Dock has a short PATH, so the
    usual install places are searched too."""
    env = _clean_environment()
    candidates = [shutil.which("node", path=env.get("PATH")), shutil.which("node")]
    if sys.platform == "win32":
        candidates += [os.path.join(os.environ.get(v, ""), "nodejs", "node.exe") for v in ("ProgramFiles", "ProgramFiles(x86)")]
    else:
        candidates += ["/opt/homebrew/bin/node", "/usr/local/bin/node", "/usr/bin/node"]
        nvm = os.path.expanduser("~/.nvm/versions/node")
        if os.path.isdir(nvm):
            candidates += [os.path.join(nvm, v, "bin", "node") for v in sorted(os.listdir(nvm), reverse=True)]
    found = ""
    for node in candidates:
        if not node or not os.path.isfile(node):
            continue
        try:
            version = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=20, env=env).stdout.strip()
        except Exception:
            continue
        found = found or version
        m = re.match(r"v(\d+)", version)
        if m and int(m.group(1)) >= LEADSEG_MIN_NODE:
            return node, version
    return None, (f"Node.js {found} is too old" if found else "Node.js was not found")


def leadseg_installed(script: str) -> bool:
    """Whether the command line's parts (npm install in its folder) are there."""
    root = os.path.dirname(os.path.dirname(script))
    return os.path.isdir(os.path.join(root, "node_modules", "onnxruntime-node"))


def install_leadseg(script: str, node: str, log: Callable[[str], None]) -> None:
    """npm install in the command line's folder (once; needs internet, ~300 MB)."""
    root = os.path.dirname(os.path.dirname(script))
    npm = os.path.join(os.path.dirname(node), "npm.cmd" if sys.platform == "win32" else "npm")
    if not os.path.isfile(npm):
        npm = shutil.which("npm") or npm
    env = _clean_environment()
    env["PATH"] = os.path.dirname(node) + os.pathsep + env.get("PATH", "")

    def work(post):
        proc = subprocess.Popen([npm, "install", "--no-audit", "--no-fund"], cwd=root, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, shell=sys.platform == "win32")
        for line in proc.stdout:
            if line.strip():
                post(lambda line=line: log(line.rstrip()))
        return proc.wait()

    if run_keeping_ui_responsive(work) != 0 or not leadseg_installed(script):
        raise RuntimeError(f"Installing the LeadSeg command line failed. In a terminal, run:\n  cd \"{root}\" && npm install")


def engine_device() -> str:
    device = _setting(LEADSEG_DEVICE_SETTING).lower()
    if device in ("cpu", "webgpu", "cuda"):
        return device
    return "webgpu" if sys.platform == "darwin" else "cpu"  # as the command line's own default; fp32 either way


def run_leadseg(script: str, node: str, args: list[str], log: Callable[[str], None] | None,
                progress: Callable[[float, str], None] | None) -> None:
    """Run the LeadSeg command line, passing its log and progress on; raise with its message if it fails."""
    env = _clean_environment()
    env["PATH"] = os.path.dirname(node) + os.pathsep + env.get("PATH", "")
    cmd = [node, script, *args, "--progress-lines"]
    if log:
        log("LeadSeg engine: " + " ".join(f'"{a}"' if " " in a else a for a in cmd[1:]))
    failure: list[str] = []

    def work(post):
        proc = subprocess.Popen(cmd, env=env, text=True, encoding="utf-8", errors="replace",
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for raw in proc.stdout:
            line = raw.rstrip()
            if line.startswith("@progress "):
                _, frac, *message = line.split(" ", 2)
                if progress:
                    post(lambda f=float(frac), m=(message[0] if message else ""): progress(f, m))
                continue
            if "FAILED:" in line:
                failure.append(line.split("FAILED:", 1)[1].strip())
            elif line.startswith("leadseg: "):
                failure.append(line[len("leadseg: "):])
            if line.strip() and log:
                post(lambda line=line: log(line))
        return proc.wait()

    code = run_keeping_ui_responsive(work)
    if code != 0:
        raise RuntimeError(failure[-1] if failure else f"The LeadSeg command line stopped (exit code {code}).")


class LeadSegEngine:
    """The LeadSeg command line, found, checked and (after asking) installed. ``LeadSegEngine.find()`` → None if this
    module is not in a LeadSeg zip (then the PyTorch pipeline is used)."""

    def __init__(self, script: str):
        self.script = script
        self.node = None

    @classmethod
    def find(cls):
        script = find_leadseg_script()
        return cls(script) if script else None

    def ready(self, log: Callable[[str], None]) -> None:
        if self.node is None:
            node, version = find_node()
            if not node:
                raise RuntimeError(f"{version}. The LeadSeg engine needs Node.js {LEADSEG_MIN_NODE} or newer: install it "
                                   "from https://nodejs.org and restart Slicer.")
            self.node = node
            log(f"LeadSeg engine: {self.script} (Node.js {version}).")
        if not leadseg_installed(self.script):
            if not slicer.util.confirmOkCancelDisplay(
                    _("The LeadSeg command line, which this module uses to segment, is not installed yet.\n\n"
                      "Install it now? (once; needs internet, about 300 MB)")):
                raise RuntimeError("The LeadSeg command line is not installed.")
            install_leadseg(self.script, self.node, log)

    def run(self, args, log, progress) -> None:
        run_leadseg(self.script, self.node, args, log, progress)


class DBSLeadSegment(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = _("DBS Lead Segment")
        self.parent.categories = [translate("qSlicerAbstractCoreModule", "Segmentation")]
        self.parent.dependencies = []
        self.parent.contributors = ["DBS Lead Segment"]
        self.parent.helpText = _(
            """
            Segment DBS leads from CT using a bundled 2D U-Net per slice.
            Same workflow as the LeadSeg web app: skull removal with Brainchop's MindGrab, then the network, hole fill and gap fill.
            Default preprocessing matches training: CT clip [-1024, 3071], per-slice z-score, mask threshold 0.99999398.
            Install PyTorch in Slicer’s Python; model weights ship with the extension.
            Inference uses CUDA, Apple MPS, or CPU with batched slice processing.
            """ 
        )
        self.parent.acknowledgementText = _(
            """
            Skull removal uses Brainchop's MindGrab (<a href="https://brainchop.org">brainchop.org</a>; MIT licence;
            Fani et al., NeuroImage 2026). The native MindGrab program and its licence and third-party notices are in
            Resources/MindGrab. Research use only, not for clinical decisions.
            """
        )


@parameterNodeWrapper
class DBSLeadSegmentParameterNode:
    inputVolume: vtkMRMLScalarVolumeNode | None = None
    outputMaskName: str = ""
    selectedModel: str = ""
    applyPreprocessing: bool = True
    probabilityThreshold: Annotated[float, WithinRange(0.0, 1.0)] = DEFAULT_PROBABILITY_THRESHOLD
    useMindGrab: bool = True  # remove the skull with MindGrab first (as the web app); untick for deskulled CTs
    sliceAxis: Annotated[int, WithinRange(0, 2)] = 0
    # Slices per forward pass (memory vs speed only; does not change the mask).
    inferenceBatchSize: Annotated[int, WithinRange(1, 512)] = _DEFAULT_INFERENCE_BATCH_SIZE
    # 3D post-processing (Post-Processing section). Hole fill and gap fill are on by default, as in the web app.
    gapFillEnabled: bool = True
    gapFillTolerance: Annotated[int, WithinRange(0, 5)] = DEFAULT_GAP_FILL_TOLERANCE
    gapFillHuCheck: bool = True
    gapFillMinHu: Annotated[float, WithinRange(-1024.0, 10000.0)] = DEFAULT_GAP_FILL_MIN_HU
    holeFillEnabled: bool = DEFAULT_HOLE_FILL_ENABLED
    # Optional true-size lead model (Settings → Lead Model); runs after segmentation, not part of segment().
    leadModelEnabled: bool = False
    leadModelType: Annotated[str, Choice(LEAD_MODEL_CHOICES)] = DEFAULT_LEAD_MODEL
    leadModelDiameter: Annotated[float, WithinRange(0.5, 3.0)] = LEAD_MODELS[DEFAULT_LEAD_MODEL]


class DBSLeadSegmentWidget(ScriptedLoadableModuleWidget, VTKObservationMixin):
    def __init__(self, parent=None) -> None:
        ScriptedLoadableModuleWidget.__init__(self, parent)
        VTKObservationMixin.__init__(self)
        self.logic = None
        self._parameterNode = None
        self._parameterNodeGuiTag = None
        self._syncingModelSelector = False
        self._syncingOutputMaskName = False
        self._batchRunning = False
        self._batchStopRequested = False
        self._singleMask = None  # last Single CT mask saved/loaded (target of Save edited mask)
        self._singleRunning = False

    def setup(self) -> None:
        ScriptedLoadableModuleWidget.setup(self)
        self.uiWidget = slicer.util.loadUI(self.resourcePath("UI/DBSLeadSegment.ui"))
        self.layout.addWidget(self.uiWidget)
        self.ui = slicer.util.childWidgetVariables(self.uiWidget)
        self.uiWidget.setMRMLScene(slicer.mrmlScene)
        self.logic = DBSLeadSegmentLogic()
        self._configureProbabilityThresholdSlider()
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.StartCloseEvent, self.onSceneStartClose)
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.EndCloseEvent, self.onSceneEndClose)
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.NodeAddedEvent, self.onSceneNodeAdded)
        self.ui.segmentButton.connect("clicked(bool)", self.onSegmentButton)
        self.ui.batchButton.connect("clicked(bool)", self.onBatchButton)
        self.ui.batchSaveButton.connect("clicked(bool)", self.onBatchSaveButton)
        self.ui.singleSaveButton.connect("clicked(bool)", self.onSingleSaveButton)
        self._restoreBatchSettings()
        self.ui.modeTabWidget.connect("currentChanged(int)", self._onModeTabChanged)
        self.ui.useMindGrabCheckBox.connect("toggled(bool)", self._checkCanSegment)
        for checkbox in (self.ui.gapFillCheckBox, self.ui.gapFillHuCheckBox):
            checkbox.connect("toggled(bool)", self._updatePostprocessControls)
        self.ui.inputSelector.connect("currentNodeChanged(vtkMRMLNode*)", self.onInputVolumeChanged)
        self.ui.modelSelectorComboBox.connect("currentTextChanged(QString)", self.onModelSelectionChanged)
        self.ui.leadModelTypeCombo.clear()
        self.ui.leadModelTypeCombo.addItems(LEAD_MODEL_CHOICES)
        self.ui.leadModelTypeCombo.connect("currentTextChanged(QString)", self._onLeadModelTypeChanged)
        self.ui.leadModelCheckBox.connect("toggled(bool)", self._updateLeadModelControls)
        self._refreshModelSelector()
        self._fitModeTabToPage()
        self.initializeParameterNode()

    def _refreshModelSelector(self) -> None:
        model_files = discover_model_files()
        self._syncingModelSelector = True
        try:
            combo = self.ui.modelSelectorComboBox
            combo.clear()
            combo.addItems(model_files)
            combo.setEnabled(bool(model_files))
            if not model_files:
                combo.setToolTip(_("No .pth weights found under: ") + models_directory())
            elif find_leadseg_script():
                combo.setToolTip(_("Fold model or ensemble, run by the LeadSeg engine (ONNX, the same as the web app)."))
            else:
                combo.setToolTip(_("Select bundled 2D U-Net checkpoint (.pth) for segmentation."))
            logging.info("DBSLeadSegment models dir=%s entries=%s", models_directory(), model_files)
        finally:
            self._syncingModelSelector = False
        self._checkCanSegment()

    def _bindSelectorsToScene(self) -> None:
        """Ensure node comboboxes see all scene volumes (incl. subject hierarchy)."""
        scene = slicer.mrmlScene
        if not scene:
            return
        if self.uiWidget:
            self.uiWidget.setMRMLScene(scene)
        input_selector = self.ui.inputSelector
        try:
            input_selector.setNodeTypes(["vtkMRMLScalarVolumeNode", "vtkMRMLVolumeNode"])
        except Exception:
            pass
        input_selector.setMRMLScene(scene)
        input_selector.showChildNodeTypes = True
        input_selector.setEnabled(True)

    @staticmethod
    def _scene_scalar_volumes():
        nodes = []
        scene = slicer.mrmlScene
        if not scene:
            return nodes
        for class_name in ("vtkMRMLScalarVolumeNode", "vtkMRMLVolumeNode"):
            count = scene.GetNumberOfNodesByClass(class_name)
            for i in range(count):
                node = scene.GetNthNodeByClass(i, class_name)
                if node and node not in nodes:
                    nodes.append(node)
        return nodes

    @staticmethod
    def _combo_current_text(combo) -> str:
        """QComboBox.currentText is a method in some Slicer/Qt builds and a property in others."""
        current_text = getattr(combo, "currentText", "")
        if callable(current_text):
            current_text = current_text()
        return str(current_text or "").strip()

    def _configureProbabilityThresholdSlider(self) -> None:
        """Pin the threshold display to a fixed 8 decimals so the default operating point is shown in full.

        The default (``DEFAULT_PROBABILITY_THRESHOLD``) needs all 8 decimals to be distinguishable from
        neighbouring thresholds. CTK's adaptive decimal modes (``DecimalsByValue``/``DecimalsAsMax``) let the
        spin box shrink the shown precision and round the display, so they are deliberately not used here.
        """
        self._configureFixedDecimalsSlider(self.ui.probabilityThresholdSlider)

    @staticmethod
    def _configureFixedDecimalsSlider(slider) -> None:
        """Fixed ``PROBABILITY_THRESHOLD_DECIMALS``-decimal display/step for a probability ctkSliderWidget."""
        slider.decimals = PROBABILITY_THRESHOLD_DECIMALS
        slider.singleStep = 10.0**-PROBABILITY_THRESHOLD_DECIMALS
        slider.pageStep = 0.01
        spin = None
        for accessor in ("spinBox", "SpinBox"):
            candidate = getattr(slider, accessor, None)
            if candidate is None:
                continue
            spin = candidate() if callable(candidate) else candidate
            if spin is not None:
                break
        if spin is None:
            return
        try:
            import ctk

            spin.setDecimalsOption(ctk.ctkDoubleSpinBox.FixedDecimals)
            spin.setDecimals(PROBABILITY_THRESHOLD_DECIMALS)
            spin.setSizeHintPolicy(ctk.ctkDoubleSpinBox.SizeHintByValue)
        except Exception:
            pass

    def _applyModelDefaults(self, model_name: str) -> None:
        if not self._parameterNode or not model_name:
            return
        self._parameterNode.applyPreprocessing = model_default_preprocessing(model_name)

    def onModelSelectionChanged(self, model_name: str) -> None:
        if self._syncingModelSelector or not self._parameterNode:
            return
        if not model_name:
            return
        if self._parameterNode.selectedModel == model_name:
            return
        self._parameterNode.selectedModel = model_name
        self._applyModelDefaults(model_name)
        if self.logic:
            self.logic.invalidate_model_cache()

    @staticmethod
    def _default_output_mask_name(input_volume) -> str:
        base_name = input_volume.GetName() if input_volume else ""
        base_name = base_name.strip() or "CT"
        return f"{base_name}_segmentation"

    def _resolve_output_mask_name(self, input_volume) -> str:
        if not self._parameterNode:
            return self._default_output_mask_name(input_volume)
        name = self._parameterNode.outputMaskName.strip()
        return name or self._default_output_mask_name(input_volume)

    def _updateSuggestedOutputMaskName(self, input_volume=None) -> None:
        if not self._parameterNode or self._syncingOutputMaskName:
            return
        if self._parameterNode.outputMaskName.strip():
            return
        if input_volume is None:
            input_volume = self.ui.inputSelector.currentNode()
        if not input_volume:
            return
        self._syncingOutputMaskName = True
        try:
            self._parameterNode.outputMaskName = self._default_output_mask_name(input_volume)
        finally:
            self._syncingOutputMaskName = False

    def onInputVolumeChanged(self, node) -> None:
        """User picked a volume from the scene list.

        The parameter node is written here instead of leaving it to ``connectGui``. This slot is
        connected in ``setup()``, before the wrapper connects its own, so Qt runs it first — while
        ``inputVolume`` is still stale. Touching any parameter (the suggested output name, below)
        makes the wrapper push every bound value back to the widgets, which would write that stale
        ``None`` into the selector and visibly clear the pick the user just made.
        """
        if node is None:
            return
        if self._parameterNode is not None and self._parameterNode.inputVolume is not node:
            try:
                self._parameterNode.inputVolume = node
            except Exception:
                pass
            # A different CT: the old output name belongs to the previous CT (and with Skip existing would load
            # that CT's mask), so start from this CT's default name.
            self._setOutputMaskName(self._default_output_mask_name(node))
        self._updateSuggestedOutputMaskName(node)
        self._checkCanSegment()

    def _setOutputMaskName(self, name: str) -> None:
        self._syncingOutputMaskName = True
        try:
            self._parameterNode.outputMaskName = name
        finally:
            self._syncingOutputMaskName = False

    def _updatePostprocessControls(self, *_args) -> None:
        """Grey out post-processing fields whose feature is switched off."""
        gap = bool(self.ui.gapFillCheckBox.checked)
        hu = gap and bool(self.ui.gapFillHuCheckBox.checked)
        for widget in (self.ui.label_gapFillTolerance, self.ui.gapFillToleranceSpinBox,
                       self.ui.label_gapFillHuCheck, self.ui.gapFillHuCheckBox):
            widget.enabled = gap
        for widget in (self.ui.label_gapFillMinHu, self.ui.gapFillMinHuSpinBox):
            widget.enabled = hu

    def cleanup(self) -> None:
        self.removeObservers()

    def enter(self) -> None:
        if not self.logic:
            return
        self.initializeParameterNode()

    def exit(self) -> None:
        if self._parameterNode:
            self._parameterNode.disconnectGui(self._parameterNodeGuiTag)
            self._parameterNodeGuiTag = None

    def onSceneStartClose(self, caller, event) -> None:
        self._setSingleMask(None)
        self.ui.batchSaveButton.enabled = False
        self.setParameterNode(None)

    def onSceneEndClose(self, caller, event) -> None:
        if self.parent.isEntered:
            self.initializeParameterNode()

    @staticmethod
    def _node_in_scene(node) -> bool:
        return bool(node and node.GetScene() and node.GetID())

    @staticmethod
    def _get_active_scalar_volume():
        selection_node = slicer.app.applicationLogic().GetSelectionNode()
        if not selection_node:
            return None
        active_id = selection_node.GetActiveVolumeID()
        if not active_id:
            return None
        node = slicer.mrmlScene.GetNodeByID(active_id)
        if node and (node.IsA("vtkMRMLScalarVolumeNode") or node.IsA("vtkMRMLVolumeNode")):
            return node
        return None

    @staticmethod
    def _get_latest_scalar_volume():
        volumes = DBSLeadSegmentWidget._scene_scalar_volumes()
        return volumes[-1] if volumes else None

    @staticmethod
    def _strip_display_nodes(volume_node) -> None:
        while volume_node.GetNumberOfDisplayNodes() > 0:
            volume_node.RemoveNthDisplayNodeID(0)

    @staticmethod
    @contextlib.contextmanager
    def _render_blocker():
        try:
            with slicer.util.RenderBlocker():
                yield
        except AttributeError:
            yield

    def _prepare_output_label_map(self, mask_name: str):
        """Create or reuse a label map node by name (voxel data written after inference)."""
        scene = slicer.mrmlScene
        label = scene.GetFirstNodeByName(mask_name)
        if label is not None and not label.IsA("vtkMRMLLabelMapVolumeNode"):
            scene.RemoveNode(label)
            label = None
        if label is None:
            label = scene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", mask_name)

        with self._render_blocker():
            self._strip_display_nodes(label)
        return label

    def _syncInputsFromScene(self) -> None:
        """Default input CT only when nothing is selected yet; never auto-create output."""
        if not self._parameterNode:
            return

        if self._parameterNode.inputVolume and not self._node_in_scene(self._parameterNode.inputVolume):
            self._parameterNode.inputVolume = None

        if not self._node_in_scene(self._parameterNode.inputVolume):
            chosen = self._get_active_scalar_volume() or self._get_latest_scalar_volume()
            if chosen:
                self._parameterNode.inputVolume = chosen

        self._updateSuggestedOutputMaskName(self._parameterNode.inputVolume)
        self._checkCanSegment()

    def onSceneNodeAdded(self, caller, event) -> None:
        if not self._parameterNode or not self.parent.isEntered:
            return
        if self._node_in_scene(self._parameterNode.inputVolume):
            return
        node = None
        try:
            node_id = event.GetCallDataAsString()
            if node_id:
                node = slicer.mrmlScene.GetNodeByID(node_id)
        except Exception:
            pass
        if node and (node.IsA("vtkMRMLScalarVolumeNode") or node.IsA("vtkMRMLVolumeNode")):
            self._syncInputsFromScene()

    def initializeParameterNode(self) -> None:
        if not self.logic:
            return
        self.setParameterNode(self.logic.getParameterNode())

    def setParameterNode(self, inputParameterNode: DBSLeadSegmentParameterNode | None) -> None:
        if self._parameterNode:
            self._parameterNode.disconnectGui(self._parameterNodeGuiTag)
        self._parameterNode = inputParameterNode
        if self._parameterNode:
            self._bindSelectorsToScene()
            self._parameterNodeGuiTag = self._parameterNode.connectGui(self.ui)
            self._refreshModelSelector()
            model_files = discover_model_files()
            if model_files:
                selected_model = (
                    self._parameterNode.selectedModel
                    if self._parameterNode.selectedModel in model_files
                    else ""
                )
                if not selected_model:
                    selected_model = default_model_filename()
                    self._parameterNode.selectedModel = selected_model
                    self._applyModelDefaults(selected_model)
                self._syncingModelSelector = True
                try:
                    self.ui.modelSelectorComboBox.setCurrentText(selected_model)
                finally:
                    self._syncingModelSelector = False
            self._syncInputsFromScene()
            self._updatePostprocessControls()
            self._updateLeadModelControls()
            self._checkCanSegment()

    def _checkCanSegment(self, caller=None, event=None) -> None:
        input_node = self.ui.inputSelector.currentNode()
        model_ok = bool(discover_model_files())
        if self._singleRunning:  # UI stays live during a run; never start a second, nested one
            self.ui.segmentButton.enabled = False
            self.ui.batchButton.enabled = False
            return
        if not self._batchRunning:
            self.ui.batchButton.enabled = model_ok
        if self._batchRunning:
            self.ui.segmentButton.enabled = False
            return
        if input_node and model_ok:
            if self._parameterNode and self._parameterNode.useMindGrab:
                self.ui.segmentButton.toolTip = _("Remove the skull with MindGrab and segment leads")
            else:
                self.ui.segmentButton.toolTip = _(
                    "Segment leads from deskulled CT; the mask is saved next to the CT file (ITK-SNAP compatible)"
                )
            self.ui.segmentButton.enabled = True
        elif not model_ok:
            self.ui.segmentButton.toolTip = _("No model weights found in the extension Resources/Models folder.")
            self.ui.segmentButton.enabled = False
        else:
            self.ui.segmentButton.toolTip = _("Select an input CT volume")
            self.ui.segmentButton.enabled = False

    def _appendLog(self, msg: str) -> None:
        self.ui.progressLog.appendPlainText(msg)
        sb = self.ui.progressLog.verticalScrollBar()
        try:
            mx = sb.maximum()
        except TypeError:
            mx = sb.maximum
        sb.setValue(mx)

    def _refreshProgressLog(self) -> None:
        slicer.app.processEvents()

    def _setProgress(self, percent: float, label: str = "") -> None:
        bar = self.ui.progressBar
        bar.setValue(int(round(max(0.0, min(100.0, percent)))))
        bar.setFormat(f"{label} %p%" if label else "%p%")
        slicer.app.processEvents()

    def _setBatchProgress(self, percent: float, label: str) -> None:
        """Whole-batch bar (only visible in batch mode); the main bar shows the current CT."""
        bar = self.ui.batchProgressBar
        bar.setValue(int(round(max(0.0, min(100.0, percent)))))
        bar.setFormat(f"{label} · %p%")

    def onSegmentButton(self) -> None:
        # processEvents() during the run keeps the UI live, so block re-entry via both run buttons.
        if self._singleRunning or self._batchRunning:
            return
        self._singleRunning = True
        self._checkCanSegment()
        try:
            self._runSegmentation()
        finally:
            self._singleRunning = False
            self._checkCanSegment()

    def _segmentSettings(self) -> dict:
        """Keyword arguments for ``logic.segment`` from the current UI (shared by single and batch mode)."""
        model_name = self._combo_current_text(self.ui.modelSelectorComboBox)
        if not model_name:
            model_name = self._parameterNode.selectedModel
        return dict(
            selected_model=model_name,
            probability_threshold=self._parameterNode.probabilityThreshold,
            apply_preprocessing=bool(self._parameterNode.applyPreprocessing),
            use_mindgrab=bool(self._parameterNode.useMindGrab),
            slice_axis=self._parameterNode.sliceAxis,
            inference_batch_size=int(self._parameterNode.inferenceBatchSize),
            gap_fill=bool(self._parameterNode.gapFillEnabled),
            gap_fill_tolerance=int(self._parameterNode.gapFillTolerance),
            gap_fill_hu_check=bool(self._parameterNode.gapFillHuCheck),
            gap_fill_min_hu=float(self._parameterNode.gapFillMinHu),
            hole_fill=bool(self._parameterNode.holeFillEnabled),
        )

    # ---- Batch (folder) mode ----

    _BATCH_SETTINGS_PREFIX = "DBSLeadSegment/batch"

    def _restoreBatchSettings(self) -> None:
        try:
            settings = qt.QSettings()
            folder = settings.value(f"{self._BATCH_SETTINGS_PREFIX}Folder", "")
            if folder and os.path.isdir(folder):
                self.ui.batchFolderButton.directory = folder
            pattern = settings.value(f"{self._BATCH_SETTINGS_PREFIX}Pattern", "")
            if pattern:
                self.ui.batchPatternLineEdit.text = pattern
            tab = int(settings.value("DBSLeadSegment/modeTab", 0) or 0)
            if 0 <= tab < self.ui.modeTabWidget.count:
                self.ui.modeTabWidget.currentIndex = tab
        except Exception:  # settings are a convenience only
            logging.debug("Could not restore batch settings", exc_info=True)

    def _fitModeTabToPage(self) -> None:
        """Size the tab widget to the visible page (QTabWidget otherwise reserves the tallest page's height)."""
        tabs = self.ui.modeTabWidget
        for i in range(tabs.count):
            policy = qt.QSizePolicy.Preferred if i == tabs.currentIndex else qt.QSizePolicy.Ignored
            tabs.widget(i).setSizePolicy(policy, policy)
        tabs.adjustSize()

    def _onModeTabChanged(self, index: int) -> None:
        self._fitModeTabToPage()
        self._saveModeTab(index)

    def _saveModeTab(self, index: int) -> None:
        """Reopen on the Single CT / Batch Processing tab the user last used."""
        try:
            qt.QSettings().setValue("DBSLeadSegment/modeTab", int(index))
        except Exception:
            logging.debug("Could not save mode tab", exc_info=True)

    def _saveBatchSettings(self, folder: str, pattern: str) -> None:
        try:
            settings = qt.QSettings()
            settings.setValue(f"{self._BATCH_SETTINGS_PREFIX}Folder", folder)
            settings.setValue(f"{self._BATCH_SETTINGS_PREFIX}Pattern", pattern)
        except Exception:
            logging.debug("Could not save batch settings", exc_info=True)

    @staticmethod
    def _find_volume_loaded_from(path: str):
        """Volume node in the scene whose storage file is ``path`` (so re-runs reuse, not duplicate)."""
        target = os.path.normcase(os.path.abspath(path))
        for node in slicer.util.getNodesByClass("vtkMRMLVolumeNode"):
            storage = node.GetStorageNode()
            filename = storage.GetFileName() if storage else None
            if filename and os.path.normcase(os.path.abspath(filename)) == target:
                return node
        return None

    @classmethod
    def _find_batch_mask_node(cls, mask_path: str):
        """Label map in the scene for ``mask_path``: a batch mask (by attribute) or one loaded from that file."""
        target = os.path.normcase(os.path.abspath(mask_path))
        for node in slicer.util.getNodesByClass("vtkMRMLLabelMapVolumeNode"):
            linked = node.GetAttribute(MASK_PATH_ATTRIBUTE)
            if linked and os.path.normcase(os.path.abspath(linked)) == target:
                return node
        node = cls._find_volume_loaded_from(mask_path)
        return node if node is not None and node.IsA("vtkMRMLLabelMapVolumeNode") else None

    # ---- "Save edited mask(s)": greyed out until a run (or Skip existing) has produced a mask to re-save ----

    def _setSingleMask(self, node) -> None:
        """Remember the Single CT tab's last saved/loaded mask; Save edited mask is enabled only while there is one."""
        self._singleMask = node
        self.ui.singleSaveButton.enabled = node is not None

    def onSingleSaveButton(self) -> None:
        """Re-save the Single CT mask (with any edits) on its CT's exact grid."""
        node = self._singleMask
        if node is None or not self._node_in_scene(node):
            self._setSingleMask(None)
            slicer.util.errorDisplay(_("The mask is no longer in the scene. Click Segment first."))
            return
        self._saveLinkedMasks([node])

    def onBatchSaveButton(self) -> None:
        """Re-save every batch mask in the scene (with any edits), each on its CT's exact grid."""
        nodes = [
            n
            for n in slicer.util.getNodesByClass("vtkMRMLLabelMapVolumeNode")
            if n.GetAttribute(MASK_PATH_ATTRIBUTE) and n.GetAttribute(MASK_REFERENCE_ATTRIBUTE)
        ]
        if not nodes:
            self.ui.batchSaveButton.enabled = False
            slicer.util.errorDisplay(_("No batch masks in the scene. Run Segment folder first."))
            return
        self._saveLinkedMasks(nodes)

    def _saveLinkedMasks(self, nodes) -> set:
        """Write each mask to its ``MASK_PATH_ATTRIBUTE`` file on the grid of its ``MASK_REFERENCE_ATTRIBUTE`` CT.

        Returns the nodes that were saved.
        """
        saved, failed = set(), []
        self._appendLog("")
        for n in nodes:
            mask_path = n.GetAttribute(MASK_PATH_ATTRIBUTE)
            try:
                save_mask_like_reference(n, mask_path, n.GetAttribute(MASK_REFERENCE_ATTRIBUTE))
                self._appendLog(f"Saved: {mask_path}")
                saved.add(n)
            except Exception as e:
                logging.exception("Saving %s failed", mask_path)
                failed.append(f"{mask_path}: {e}")
        msg = f"Saved {len(saved)} mask(s) on their CT grids" + (f"; {len(failed)} failed." if failed else ".")
        self._appendLog(msg)
        if failed:
            slicer.util.warningDisplay(msg + "\n\n" + "\n".join(failed))
        else:
            slicer.util.showStatusMessage(msg, 5000)
        return saved

    def onBatchButton(self) -> None:
        if self._singleRunning:
            return
        if self._batchRunning:
            # processEvents() keeps this button clickable mid-run; finish the current CT, then stop.
            self._batchStopRequested = True
            self.ui.batchButton.text = _("Stopping after current CT…")
            self.ui.batchButton.enabled = False
            return

        folder = str(self.ui.batchFolderButton.directory or "")
        pattern = self.ui.batchPatternLineEdit.text.strip() or DEFAULT_BATCH_PATTERN
        if not folder or not os.path.isdir(folder):
            slicer.util.errorDisplay(_("Choose a CT folder for batch mode."))
            return
        if self._parameterNode is None:
            self.initializeParameterNode()
        if self._parameterNode is None:
            return
        if not discover_model_files():
            slicer.util.errorDisplay(_("No model weights found in the extension Resources/Models folder."))
            return

        ct_files = find_batch_ct_files(folder, pattern)
        if not ct_files:
            slicer.util.errorDisplay(
                _("No files matching '{pattern}' (.nii, .nii.gz, .nrrd) found in {folder} or its subfolders.").format(
                    pattern=pattern, folder=folder
                )
            )
            return
        self._saveBatchSettings(folder, pattern)
        output_tag = sanitize_output_tag(self.ui.batchOutputTagLineEdit.text)

        self._batchRunning = True
        self._batchStopRequested = False
        self.ui.segmentButton.enabled = False
        self.ui.batchButton.text = _("Stop after current CT")
        try:
            self._runBatch(folder, pattern, ct_files, output_tag)
        finally:
            self._batchRunning = False
            self._batchStopRequested = False
            self.ui.batchButton.text = _("Segment folder")
            self.ui.batchButton.enabled = True
            self._checkCanSegment()

    def _runBatch(self, folder: str, pattern: str, ct_files: list[str], output_tag: str = "") -> None:
        n = len(ct_files)
        skip_existing = bool(self.ui.batchSkipExistingCheckBox.checked)
        settings = self._segmentSettings()
        self.ui.progressLog.clear()
        self._appendLog(f"Batch: {n} CT file(s) matching '{pattern}' under {folder}")
        example = os.path.basename(batch_mask_path(ct_files[0], output_tag))
        self._appendLog(f"Masks saved next to each CT as e.g. {example}")
        self._appendLog(
            f"Model: {settings['selected_model']} | MindGrab deskull: "
            + ("on" if settings["use_mindgrab"] else "off")
            + f" | skip existing masks: {'yes' if skip_existing else 'no'}"
        )
        self.ui.batchProgressBar.visible = True
        self._setBatchProgress(0, f"Batch: CT 1 of {n}")
        self._setProgress(0, "Starting…")

        segmented, skipped, failed = [], [], []
        batch_masks = []
        last_ct = last_mask = None
        t_batch0 = time.perf_counter()
        for i, ct_path in enumerate(ct_files):
            if self._batchStopRequested:
                self._appendLog(f"Stopped by user after {i} of {n} CT(s).")
                break
            rel = os.path.relpath(ct_path, folder)
            mask_path = batch_mask_path(ct_path, output_tag)
            self._appendLog("")
            self._appendLog(f"===== [{i + 1}/{n}] {rel} =====")

            def progress(percent: float, label: str, i=i) -> None:
                # Main bar: this CT only. Batch bar: overall, with a time estimate once there is some history.
                self._setProgress(percent, f"CT {i + 1}/{n}: {label}")
                overall = (i + percent / 100.0) / n
                elapsed = time.perf_counter() - t_batch0
                eta = ""
                if overall >= 0.02 and elapsed >= 10:
                    eta = f" · {format_remaining_time(elapsed / overall * (1.0 - overall))} left"
                self._setBatchProgress(100.0 * overall, f"Batch: CT {i + 1} of {n}{eta}")

            progress(0, "Loading CT…")
            t0 = time.perf_counter()
            try:
                ct_node = self._find_volume_loaded_from(ct_path) or slicer.util.loadVolume(ct_path, {"show": False})
                if skip_existing and os.path.isfile(mask_path):
                    mask_node = self._find_batch_mask_node(mask_path) or slicer.util.loadLabelVolume(
                        mask_path, {"show": False}
                    )
                    self._appendLog(f"Skipped (mask already exists, loaded for review): {mask_path}")
                    skipped.append(rel)
                else:
                    mask_node = self._find_batch_mask_node(mask_path)
                    if mask_node is None:
                        mask_node = slicer.mrmlScene.AddNewNodeByClass(
                            "vtkMRMLLabelMapVolumeNode",
                            f"{ct_node.GetName()}{'_' + output_tag if output_tag else ''}{SEGMENTATION_SUFFIX}",
                        )
                    self.logic.segment(
                        ct_node,
                        mask_node,
                        **settings,
                        log_callback=self._appendLog,
                        log_refresh=self._refreshProgressLog,
                        progress_callback=progress,
                    )
                    save_mask_like_reference(mask_node, mask_path, ct_path)
                    self._appendLog(f"Saved mask: {mask_path} ({time.perf_counter() - t0:.1f}s)")
                    segmented.append(rel)
                # Lets "Save edited masks" write corrections back on the CT's own grid.
                mask_node.SetAttribute(MASK_PATH_ATTRIBUTE, mask_path)
                mask_node.SetAttribute(MASK_REFERENCE_ATTRIBUTE, ct_path)
                self._makeLeadModel(mask_node, ct_node, mask_path, ct_path)
                last_ct, last_mask = ct_node, mask_node
                batch_masks.append(mask_node)
            except Exception as e:  # keep going: one bad CT should not stop the whole batch
                logging.exception("Batch segmentation failed for %s", ct_path)
                self._appendLog(f"FAILED: {e}")
                failed.append(rel)
            self._refreshProgressLog()

        self.ui.batchSaveButton.enabled = bool(batch_masks)
        elapsed = time.perf_counter() - t_batch0
        summary = (
            f"Batch finished in {elapsed / 60:.1f} min: {len(segmented)} segmented, "
            f"{len(skipped)} skipped, {len(failed)} failed"
            + (f", {n - len(segmented) - len(skipped) - len(failed)} not run (stopped)" if self._batchStopRequested else "")
            + "."
        )
        self._appendLog("")
        self._appendLog(summary)
        self._setProgress(100.0 if not self._batchStopRequested else self.ui.progressBar.value, "Last CT done")
        done = len(segmented) + len(skipped) + len(failed)
        self._setBatchProgress(
            100.0 * done / n,
            f"Batch {'stopped' if self._batchStopRequested else 'done'}: {len(segmented)} segmented, "
            f"{len(skipped)} skipped, {len(failed)} failed ({elapsed / 60:.0f} min)",
        )
        if last_ct is not None:
            slicer.util.setSliceViewerLayers(background=last_ct, label=last_mask, fit=True)
        if failed:
            slicer.util.warningDisplay(
                summary + "\n\n" + _("Failed:") + "\n" + "\n".join(failed) + "\n\n" + _("See the progress log for details.")
            )

    # ---- Optional true-size lead model ----

    def _onLeadModelTypeChanged(self, name: str) -> None:
        """Picking a lead type fills in its diameter; Custom leaves the diameter for the user to set."""
        if self._parameterNode is not None and name in LEAD_MODELS:
            self._parameterNode.leadModelDiameter = LEAD_MODELS[name]
        self._updateLeadModelControls()

    def _updateLeadModelControls(self, *_args) -> None:
        on = bool(self.ui.leadModelCheckBox.checked)
        for widget in (self.ui.label_leadModelType, self.ui.leadModelTypeCombo):
            widget.enabled = on
        custom = self._combo_current_text(self.ui.leadModelTypeCombo) == LEAD_MODEL_CUSTOM
        for widget in (self.ui.label_leadModelDiameter, self.ui.leadModelDiameterSpinBox):
            widget.enabled = on and custom

    def _makeLeadModel(self, mask_node, ct_node, mask_path: str = "", ct_path: str = ""):
        """If enabled, fit the true-size lead model for ``mask_node`` and save it next to the mask file."""
        if not (self._parameterNode and self._parameterNode.leadModelEnabled):
            return None
        name = re.sub(f"{SEGMENTATION_SUFFIX}$", "", mask_node.GetName()) + LEAD_MODEL_SUFFIX
        node = slicer.mrmlScene.GetFirstNodeByName(name)
        if node is None or not node.IsA("vtkMRMLLabelMapVolumeNode"):
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", name)
        try:
            self.logic.fit_lead_model(mask_node, ct_node, node, float(self._parameterNode.leadModelDiameter),
                                      log_callback=self._appendLog, lead_type=self._parameterNode.leadModelType)
            if mask_path and ct_path:
                path = lead_model_path(mask_path)
                save_mask_like_reference(node, path, ct_path)
                self._appendLog(f"Saved lead model: {path}")
        except Exception as e:  # optional extra: never fail the segmentation because of it
            logging.exception("Lead model failed")
            self._appendLog(f"Lead model failed: {e}")
        return node

    def _runSegmentation(self) -> None:
        self.ui.batchProgressBar.visible = False  # single-CT run: the main bar is the whole job
        self.ui.progressLog.clear()
        self._setProgress(0, "Starting…")
        self._appendLog("Starting segmentation…")
        self._refreshProgressLog()
        if self._parameterNode is None:
            self.initializeParameterNode()
        if self._parameterNode is None:
            return

        input_node = self.ui.inputSelector.currentNode()
        if not input_node:
            slicer.util.errorDisplay(_("Select an input CT volume before segmenting."))
            return

        mask_name = self._resolve_output_mask_name(input_node)
        self._appendLog(f"Output mask name: {mask_name}")
        if self.ui.singleSkipExistingCheckBox.checked and self._loadExistingSingleMask(input_node, mask_name):
            return
        output_node = self._prepare_output_label_map(mask_name)

        succeeded = False
        with slicer.util.tryWithErrorDisplay(_("Segmentation failed."), waitCursor=False):
            self.logic.segment(
                input_node,
                output_node,
                **self._segmentSettings(),
                log_callback=self._appendLog,
                log_refresh=self._refreshProgressLog,
                progress_callback=self._setProgress,
            )
            succeeded = True
        if not succeeded:
            self.ui.progressBar.setFormat("Failed at %p%")
        else:
            self._saveSingleMask(input_node, output_node, mask_name)
            ct_path = volume_file_path(input_node)
            self._makeLeadModel(output_node, input_node, single_mask_path(ct_path, mask_name) if ct_path else "", ct_path)

        self._refreshProgressLog()
        self._syncingOutputMaskName = True
        try:
            self._parameterNode.outputMaskName = mask_name
        finally:
            self._syncingOutputMaskName = False


    def _loadExistingSingleMask(self, input_node, mask_name: str) -> bool:
        """Skip existing: if the CT's mask file is already on disk, load it for review instead of segmenting."""
        ct_path = volume_file_path(input_node)
        mask_path = single_mask_path(ct_path, mask_name) if ct_path else ""
        if not mask_path or not os.path.isfile(mask_path):
            return False
        node = self._find_batch_mask_node(mask_path) or slicer.util.loadLabelVolume(mask_path, {"show": False})
        node.SetName(mask_name)
        node.SetAttribute(MASK_PATH_ATTRIBUTE, mask_path)
        node.SetAttribute(MASK_REFERENCE_ATTRIBUTE, ct_path)
        self._setSingleMask(node)
        self._makeLeadModel(node, input_node, mask_path, ct_path)
        slicer.util.setSliceViewerLayers(background=input_node, label=node, fit=True)
        self._appendLog(f"Skipped (mask already exists, loaded for review): {mask_path}")
        self._appendLog("Untick Skip existing to segment this CT again.")
        self._setProgress(100, "Skipped: existing mask loaded")
        return True

    def _saveSingleMask(self, input_node, output_node, mask_name: str) -> None:
        """Like batch mode: save the mask next to the CT file, on the CT's exact grid (ITK-SNAP compatible)."""
        ct_path = volume_file_path(input_node)
        if not ct_path:
            self._appendLog("Mask not saved to disk: the input CT has no file (save it via File → Save).")
            return
        mask_path = single_mask_path(ct_path, mask_name)
        try:
            save_mask_like_reference(output_node, mask_path, ct_path)
        except Exception as e:
            logging.exception("Saving %s failed", mask_path)
            self._appendLog(f"Saving the mask failed: {e}")
            slicer.util.warningDisplay(_("Segmentation finished, but saving the mask failed:") + f"\n{mask_path}\n\n{e}")
            return
        # Lets "Save edited mask" write corrections back on the CT's own grid.
        output_node.SetAttribute(MASK_PATH_ATTRIBUTE, mask_path)
        output_node.SetAttribute(MASK_REFERENCE_ATTRIBUTE, ct_path)
        self._appendLog(f"Saved mask: {mask_path}")
        self._setSingleMask(output_node)


class DBSLeadSegmentLogic(ScriptedLoadableModuleLogic):
    """Segmentation logic: cached U-Net, batched inference on CUDA / MPS / CPU."""

    _model_cache: dict[str, object] = {}
    _cache_device: dict[str, object] = {}

    def __init__(self) -> None:
        ScriptedLoadableModuleLogic.__init__(self)

    def getParameterNode(self):
        return DBSLeadSegmentParameterNode(super().getParameterNode())

    def invalidate_model_cache(self) -> None:
        """Clear loaded weights (e.g. after UI model change)."""
        for _k, m in list(DBSLeadSegmentLogic._model_cache.items()):
            try:
                del m
            except Exception:
                pass
        DBSLeadSegmentLogic._model_cache.clear()
        DBSLeadSegmentLogic._cache_device.clear()
        if torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    @classmethod
    def get_or_create_model(cls, weights_path: str):
        try:
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
        except ModuleNotFoundError as e:
            raise RuntimeError(
                "PyTorch is not installed in Slicer's Python.\n\n"
                "In Slicer's Python Interactor run:\n"
                "  slicer.util.pip_install('torch')\n\n"
                "Or in Terminal (macOS, adjust path to your Slicer.app):\n"
                "  /Applications/Slicer.app/Contents/bin/PythonSlicer -m pip install torch\n\n"
                "Then restart Slicer."
            ) from e

        device = get_device()
        wkey = os.path.abspath(weights_path)

        if wkey in cls._model_cache:
            model = cls._model_cache[wkey]
            prev = cls._cache_device.get(wkey)
            if prev is not None and prev != device:
                model.to(device)
                cls._cache_device[wkey] = device
                logging.info("Moved cached model to %s", device)
            return model, device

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

        model = UNet(in_channels=1, out_channels=1)
        try:
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
        except Exception as e:
            msg = str(e)
            if "weights_only" not in msg and "Weights only load failed" not in msg:
                raise
            try:
                state = torch.load(weights_path, map_location="cpu", weights_only=False)
            except Exception as e2:
                raise RuntimeError(
                    "Failed to load model checkpoint. The file may be incompatible or untrusted.\n"
                    f"Path: {weights_path}\n"
                    f"weights_only=True error: {e}\n"
                    f"weights_only=False error: {e2}"
                ) from e2
        if isinstance(state, dict) and "network_weights" in state and isinstance(state["network_weights"], dict):
            state = state["network_weights"]
        if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        if isinstance(state, dict):
            state = {k.removeprefix("module."): v for k, v in state.items()}
        try:
            model.load_state_dict(state)
        except RuntimeError as e:
            raise RuntimeError(
                f"Selected model checkpoint is incompatible with the current 2D U-Net: {weights_path}\n{e}"
            ) from e
        model.eval()
        model.to(device)
        cls._model_cache[wkey] = model
        cls._cache_device[wkey] = device
        logging.info("Loaded 2D model from %s on %s", weights_path, device)
        return model, device

    def fit_lead_model(self, mask_node, ct_node, output_node, diameter_mm: float, log_callback=None,
                       lead_type: str = "") -> list[dict]:
        """Write a true-size lead model (tube of ``diameter_mm`` along each fitted centre line) into ``output_node``.

        Needs ``mask_node`` and ``ct_node`` on the same voxel grid (as produced by ``segment``). Returns the fitted
        leads (see ``fit_lead_centerlines``); an empty list (and an empty output) if no lead could be fitted.
        """
        def _log(msg: str) -> None:
            logging.info(msg)
            if log_callback:
                log_callback(msg)

        engine = LeadSegEngine.find()
        if engine:  # in a LeadSeg zip: the web app's lead model, through its command line
            return self._fit_lead_model_with_engine(engine, mask_node, ct_node, output_node, diameter_mm, _log, lead_type)
        mask = slicer.util.arrayFromVolume(mask_node)
        ct = slicer.util.arrayFromVolume(ct_node).astype(np.float32, copy=False)
        if mask.shape != ct.shape:
            raise ValueError(f"Lead model: mask {mask.shape} and CT {ct.shape} are on different grids.")
        si, sj, sk = ct_node.GetSpacing()
        spacing = (sk, sj, si)
        m = ijk_to_ras_of(ct_node)
        # Fitted in LAS order (axial slices), like the segmentation; the tube is put back in the stored order.
        reorder = LasReorder.plan(m)
        if reorder:
            mask, ct = reorder.to_las(np.asarray(mask)), reorder.to_las(ct)
            spacing = reorder.spacing_kji()
            m = reorder.las_ijk_to_ras
        # The tip is the inferior end: if superior (S) grows with K, the tip is at the low-K end.
        tip_at_max_k = m[2, 2] < 0
        t0 = time.perf_counter()
        leads = run_keeping_ui_responsive(
            lambda post: fit_lead_centerlines(np.asarray(mask), ct, spacing, tip_at_max_k=tip_at_max_k)
        )
        model = run_keeping_ui_responsive(lambda post: rasterize_lead_model(mask.shape, spacing, leads, diameter_mm))
        if reorder:
            model = reorder.to_stored(model)
        with DBSLeadSegmentWidget._render_blocker():
            slicer.util.updateVolumeFromArray(output_node, model)
            output_node.CopyOrientation(ct_node)
            if output_node.GetNumberOfDisplayNodes() == 0:
                output_node.CreateDefaultDisplayNodes()
        for n, lead in enumerate(leads, start=1):
            _log(
                f"Lead model {n}: {lead['n_slices']} slices, centre-line scatter {lead['rms_mm']:.2f} mm, "
                f"tip where CT falls half-way ({lead['metal_hu']:.0f} → {lead['brain_hu']:.0f} HU)."
            )
        _log(f"Lead model: {len(leads)} lead(s), {diameter_mm:.2f} mm diameter, {int(model.sum())} voxels "
             f"({time.perf_counter() - t0:.1f}s).")
        return leads

    def run_batched_inference(
        self,
        models: list,
        slice_stack: np.ndarray,
        *,
        device,
        batch_size: int,
        log_callback: Callable[[str], None] | None,
        batch_progress: Callable[[int, int], None] | None = None,
    ) -> np.ndarray:
        """Run one or more U-Nets on (N, H, W) float stack; return the (N, H, W) float32 mean probability.

        Each slice is shown to the model in training orientation (``MODEL_INPUT_TRANSPOSED``) and the
        probabilities are returned in the input stack's orientation.
        Thresholding and 3D post-processing happen once on the whole stack afterwards
        (``postprocess_probability_stack``). Kept in float32: float16 cannot represent thresholds
        such as 0.99999398 near 1.0. ``batch_progress(done_slices, total_slices)`` is called per batch.
        """
        if not models:
            raise ValueError("At least one model is required")

        n_models = len(models)
        n, _, _ = slice_stack.shape
        out = np.empty((n, slice_stack.shape[1], slice_stack.shape[2]), dtype=np.float32)
        bs = max(1, batch_size)
        parallel_ensemble = n_models > 1 and parallel_ensemble_inference_enabled(device)
        t_inf0 = time.perf_counter()
        with torch.inference_mode():
            for start in range(0, n, bs):
                end = min(start + bs, n)
                chunk = slice_stack[start:end]
                if MODEL_INPUT_TRANSPOSED:  # Slicer (J, I) -> training orientation (I, J)
                    chunk = chunk.transpose(0, 2, 1)
                chunk = np.ascontiguousarray(chunk)
                t_batch = torch.from_numpy(chunk).to(device=device, dtype=torch.float32).unsqueeze(1)
                prob_mean = _ensemble_mean_probs(models, t_batch, device, parallel=parallel_ensemble)
                prob = prob_mean.float().cpu().numpy()
                out[start:end] = prob.transpose(0, 2, 1) if MODEL_INPUT_TRANSPOSED else prob
                if batch_progress:
                    batch_progress(end, n)
        elapsed = time.perf_counter() - t_inf0
        if n_models > 1:
            parallel_note = ", parallel CUDA streams" if parallel_ensemble else ", sequential folds"
            msg = (
                f"Ensemble inference: {n} slices, {n_models} models, batch size {bs}, "
                f"device {get_device_label(device)}{parallel_note} ({elapsed:.2f}s)"
            )
        else:
            msg = (
                f"Inference: {n} slices, batch size {bs}, device {get_device_label(device)} "
                f"({elapsed:.2f}s)"
            )
        logging.info(msg)
        if log_callback:
            log_callback(msg)
        return out

    def segment(
        self,
        input_volume: vtkMRMLScalarVolumeNode,
        output_label: vtkMRMLLabelMapVolumeNode,
        selected_model: str = "",
        probability_threshold: float = DEFAULT_PROBABILITY_THRESHOLD,
        apply_preprocessing: bool = True,
        use_mindgrab: bool = True,
        slice_axis: int = 0,
        log_callback: Callable[[str], None] | None = None,
        log_refresh: Callable[[], None] | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
        gap_fill: bool = True,
        gap_fill_tolerance: int = DEFAULT_GAP_FILL_TOLERANCE,
        gap_fill_hu_check: bool = True,
        gap_fill_min_hu: float = DEFAULT_GAP_FILL_MIN_HU,
        hole_fill: bool = DEFAULT_HOLE_FILL_ENABLED,
        inference_batch_size: int | None = None,
    ) -> None:
        """The LeadSeg web app's workflow: remove the skull with MindGrab (``use_mindgrab``; voxels outside its brain
        mask become -1024 HU), run the batched 2D U-Net, post-process in 3D, write ``output_label``.

        Post-processing (``postprocess_probability_stack``) runs on the whole probability stack:
        threshold → optional hole fill (``fill_lead_holes``) → optional single-slice gap fill
        (``gap_fill_tolerance`` px; if ``gap_fill_hu_check``, only where the raw CT ≥ ``gap_fill_min_hu``).
        ``progress_callback(percent, label)`` receives coarse 0–100 progress updates.
        """

        def _log(msg: str, *, refresh: bool = False) -> None:
            logging.info(msg)
            if log_callback:
                log_callback(msg)
            if refresh and log_refresh:
                log_refresh()

        def _progress(percent: float, label: str) -> None:
            if progress_callback:
                progress_callback(percent, label)

        # Progress budget: the loading phase ends at `volume_start`; run_on_volume spans the rest.
        # MindGrab takes a few seconds, so it gets a small slice of the bar.
        volume_start = 15.0 if use_mindgrab else 5.0

        def _stage(frac: float) -> float:
            """Map a 0–1 fraction within run_on_volume onto [volume_start, 100]."""
            return volume_start + frac * (100.0 - volume_start)

        t_all0 = time.perf_counter()
        timings: dict[str, float] = {}
        _log("Segmentation pipeline started.", refresh=True)

        if not input_volume or not output_label:
            raise ValueError("Input volume and output label map are required")
        engine = LeadSegEngine.find()
        if engine:  # in a LeadSeg zip: the web app's engine, through its command line
            self._segment_with_engine(
                engine, input_volume, output_label,
                model_filename=(selected_model or "").strip() or default_model_filename(),
                probability_threshold=probability_threshold, apply_preprocessing=apply_preprocessing,
                use_mindgrab=use_mindgrab, slice_axis=slice_axis, gap_fill=gap_fill,
                gap_fill_tolerance=gap_fill_tolerance, gap_fill_hu_check=gap_fill_hu_check,
                gap_fill_min_hu=gap_fill_min_hu, hole_fill=hole_fill, log=_log, progress=_progress,
            )
            _log(f"Total segmentation: {time.perf_counter() - t_all0:.1f}s")
            _log("Done.", refresh=True)
            _progress(100, "Done")
            slicer.util.showStatusMessage(_("DBS Lead Segment: finished."), 3000)
            return
        model_filename = (selected_model or "").strip()
        if not model_filename:
            model_filename = default_model_filename()
        use_ensemble = is_ensemble_selection(model_filename)
        if use_ensemble:
            try:
                ensemble_paths = resolve_ensemble_weights_paths()
            except FileNotFoundError as e:
                raise RuntimeError(
                    "Fold ensemble weights are missing from the extension.\n\n"
                    f"Install {', '.join(ENSEMBLE_FOLD_CHECKPOINTS)} under Resources/Models, "
                    "or reinstall the extension.\n"
                    f"Details: {e}"
                ) from e
            weights_path = None
        else:
            try:
                weights_path = resolve_model_weights_path(model_filename)
            except FileNotFoundError as e:
                raise RuntimeError(
                    "Model weights are missing from the extension.\n\n"
                    "Install a .pth file under Resources/Models, or reinstall the extension.\n"
                    f"Details: {e}"
                ) from e
            ensemble_paths = []

        if slice_axis < 0 or slice_axis > 2:
            raise ValueError("slice_axis must be 0, 1, or 2")

        def run_on_volume(vol_array: np.ndarray, geometry_node) -> None:
            # A CT stored in another orientation (e.g. sagittally) is reordered to LAS, the axial orientation the
            # model was trained on: only the voxel order changes. The mask is put back in the stored order at the end.
            reorder = LasReorder.plan(ijk_to_ras_of(geometry_node))
            if reorder:
                vol_array = reorder.to_las(vol_array)
                _log(f"CT stored as {reorder.source}: reordered to LAS (axial) for segmentation, shape (KJI) "
                     f"{vol_array.shape}; the mask is put back in the stored order.")
            orig_shape = vol_array.shape
            n = orig_shape[slice_axis]
            _log(f"Volume shape (IJK): {orig_shape}")
            _log(f"Slice axis: {slice_axis} → {n} slices.")
            _log(f"Selected model: {model_filename}")
            if use_ensemble:
                _log(
                    f"Ensemble folds {ENSEMBLE_FOLDS}: {len(ensemble_paths)} models, "
                    f"mean probability, threshold={probability_threshold:.8g}."
                )

            _progress(_stage(0.0), "Preprocessing…")
            # Raw-HU gate for gap fill, taken BEFORE preprocessing: preprocess_slice_batch clips in place
            # when it receives a C-contiguous float32 stack (slice_axis 0), so vol_array is not raw after it.
            gap_fill_allowed = None
            raw_ct = volume_slices_to_stack(vol_array, slice_axis).copy() if hole_fill else None
            spacing_kji = reorder.spacing_kji() if reorder else tuple(abs(float(v)) for v in geometry_node.GetSpacing())[::-1]
            stack_spacing = (spacing_kji[slice_axis], *[spacing_kji[a] for a in range(3) if a != slice_axis])
            if gap_fill and gap_fill_hu_check:
                gap_fill_allowed = volume_slices_to_stack(vol_array, slice_axis) >= gap_fill_min_hu
            t0 = time.perf_counter()
            slice_stack = volume_slices_to_stack(vol_array, slice_axis)
            if apply_preprocessing:
                _log("Normalization mode: per-slice preprocessing (vectorized).")
                raw_stack = slice_stack
                slice_stack = run_keeping_ui_responsive(
                    lambda post: preprocess_slice_batch(raw_stack, apply_ct_windowing=True, apply_slice_zscore=True)
                )
                del raw_stack
            else:
                _log("Normalization mode: none (raw intensities passed to the model).")
            timings["preprocess"] = time.perf_counter() - t0
            _log(f"Preprocessing finished ({timings['preprocess']:.2f}s).", refresh=True)

            _log(
                "Preprocessing: "
                f"{'on' if apply_preprocessing else 'off'} "
                "(CT window [-1024, 3071] + per-slice z-score), "
                f"mask threshold={probability_threshold:.8g}."
            )

            device = get_device()
            _log(f"Inference device: {get_device_label(device)}")
            if device.type == "cpu":
                _log("(No usable CUDA or MPS device — using CPU.)")

            _progress(_stage(0.10), "Loading model…")
            weight_paths = ensemble_paths if use_ensemble else [weights_path]
            if use_ensemble:
                _log(f"Loading {len(weight_paths)} ensemble models…", refresh=True)
            t0 = time.perf_counter()
            models = []
            for path in weight_paths:
                model, model_device = self.get_or_create_model(path)
                if model_device != device:
                    raise RuntimeError(
                        f"Device mismatch: get_device()={device} but model is on {model_device}."
                    )
                models.append(model)
            timings["model_ready"] = time.perf_counter() - t0
            if use_ensemble:
                _log(
                    f"Ensemble folds: {ENSEMBLE_FOLDS} | load time: {timings['model_ready']:.1f}s",
                    refresh=True,
                )
            else:
                _log(f"Model ready (load/cache: {timings['model_ready']:.2f}s).", refresh=True)

            if inference_batch_size is not None:  # UI value; the env vars only apply when it is not given
                batch_size = max(1, min(int(inference_batch_size), 512))
            else:
                batch_size = get_ensemble_batch_size() if use_ensemble else get_inference_batch_size()
            _log(f"Batched inference batch size: {batch_size}")
            if use_ensemble and len(models) > 1:
                if parallel_ensemble_inference_enabled(device):
                    _log("Ensemble fold inference: parallel (CUDA streams).")
                elif device.type == "mps":
                    _log(
                        "Ensemble fold inference: sequential (MPS does not benefit from parallel folds; "
                        f"expect ~{len(models)}× single-fold inference time)."
                    )
                else:
                    _log("Ensemble fold inference: sequential.")

            _log("Running inference…", refresh=True)
            _progress(_stage(0.15), "Inference…")
            t0 = time.perf_counter()
            def inference_work(post):
                def on_batch(done: int, total: int) -> None:
                    post(lambda: _progress(
                        _stage(0.15 + 0.75 * done / max(1, total)), f"Inference {done}/{total} slices…"
                    ))

                def on_log(msg: str) -> None:
                    if log_callback:
                        post(lambda: log_callback(msg))

                return self.run_batched_inference(
                    models,
                    slice_stack,
                    device=device,
                    batch_size=batch_size,
                    log_callback=on_log,
                    batch_progress=on_batch,
                )

            prob_stack = run_keeping_ui_responsive(inference_work)
            del slice_stack
            timings["inference_forward"] = time.perf_counter() - t0
            _log(f"Inference complete ({timings['inference_forward']:.2f}s).", refresh=True)

            _progress(_stage(0.90), "Post-processing…")
            t0 = time.perf_counter()
            mask_stack, pp = run_keeping_ui_responsive(
                lambda post: postprocess_probability_stack(
                    prob_stack,
                    threshold=probability_threshold,
                    use_hole_fill=hole_fill,
                    ct=raw_ct,
                    spacing=stack_spacing,
                    hole_fill_min_hu=gap_fill_min_hu,
                    use_gap_fill=gap_fill,
                    gap_tol=gap_fill_tolerance,
                    gap_fill_allowed=gap_fill_allowed,
                )
            )
            del prob_stack, gap_fill_allowed, raw_ct
            timings["postprocess"] = time.perf_counter() - t0
            _log(f"Threshold > {probability_threshold:.8g}: {pp['threshold_voxels']} voxels.")
            if hole_fill:
                _log(
                    f"Hole fill (> {DEFAULT_HOLE_FILL_LOW_THRESHOLD:g} or ≥ {gap_fill_min_hu:g} HU): "
                    f"+{pp['hole_fill_added_voxels']} voxels in {len(pp['hole_fill_slices'])} slice(s)."
                )
            if gap_fill:
                slices = pp["gap_fill_slices"]
                shown = ", ".join(str(z) for z in slices[:20]) + (" …" if len(slices) > 20 else "")
                hu_note = f", raw CT ≥ {gap_fill_min_hu:g} HU" if gap_fill_hu_check else ", no HU check"
                _log(
                    f"Gap fill (tolerance {gap_fill_tolerance} px{hu_note}): +{pp['gap_fill_added_voxels']} voxels "
                    f"in {len(slices)} slice(s)" + (f" [stack indices along axis {slice_axis}: {shown}]" if slices else "")
                    + "."
                )
            _log(f"Post-processing finished ({timings['postprocess']:.2f}s); mask = {int(mask_stack.sum())} voxels.")

            _progress(_stage(0.95), "Writing mask…")
            t0 = time.perf_counter()
            out_stack = stack_predictions_to_volume(mask_stack, orig_shape, slice_axis)
            if reorder:
                out_stack = reorder.to_stored(out_stack)
            with DBSLeadSegmentWidget._render_blocker():
                slicer.util.updateVolumeFromArray(output_label, out_stack)
                output_label.CopyOrientation(geometry_node)
                if output_label.GetNumberOfDisplayNodes() == 0:
                    output_label.CreateDefaultDisplayNodes()
                display_node = output_label.GetDisplayNode()
                if display_node:
                    display_node.SetVisibility(True)
                    set_visibility_2d = getattr(display_node, "SetVisibility2D", None)
                    if callable(set_visibility_2d):
                        set_visibility_2d(True)
            timings["post_write_label"] = time.perf_counter() - t0

            timings["total"] = time.perf_counter() - t_all0
            _log("Timing (s): " + ", ".join(f"{k}={v:.3f}" for k, v in sorted(timings.items()) if k != "total"))
            _log(f"Total segmentation: {timings['total']:.3f}s")
            _log("Done.", refresh=True)
            _progress(100, "Done")
            slicer.util.showStatusMessage(_("DBS Lead Segment: finished."), 3000)

        _log("Reading input volume into memory…")
        _progress(0, "Reading volume…")
        t0 = time.perf_counter()
        vol_array = slicer.util.arrayFromVolume(input_volume).astype(np.float32, copy=True)
        timings["io_volume_to_numpy"] = time.perf_counter() - t0
        if use_mindgrab:
            # As the web app: MindGrab's brain mask of the CT file, then every voxel outside it becomes air.
            t0 = time.perf_counter()
            _progress(2, "Removing the skull (MindGrab)…")
            backend = mindgrab_backend(get_device())
            with tempfile.TemporaryDirectory(prefix="dbslead_") as tmp:
                ct_path = volume_file_path(input_volume)
                if not ct_path.lower().endswith((".nii", ".nii.gz")):  # not loaded from a NIfTI file: export it
                    ct_path = os.path.join(tmp, "ct.nii.gz")
                    if not slicer.util.exportNode(input_volume, ct_path):
                        raise RuntimeError(f"Failed to export the input volume to {ct_path}")
                mask_path = run_mindgrab(ct_path, tmp, backend, _log)
                mask_node = slicer.util.loadLabelVolume(mask_path, {"show": False})
                try:
                    brain = slicer.util.arrayFromVolume(mask_node) > 0
                finally:
                    slicer.mrmlScene.RemoveNode(mask_node)
            if brain.shape != vol_array.shape:
                raise RuntimeError(f"MindGrab's brain mask {brain.shape} and the CT {vol_array.shape} are on different grids.")
            cm3 = float(brain.sum()) * float(np.prod(input_volume.GetSpacing())) / 1000.0
            if cm3 < MIN_BRAIN_CM3:
                raise RuntimeError(f"No brain was found in this image (only {cm3:.0f} cm³).")
            vol_array[~brain] = MINDGRAB_AIR_HU
            del brain
            timings["deskull"] = time.perf_counter() - t0
            precision = "fp32" if backend == "cpu" else "fp16"
            _log(f"Deskull (Brainchop MindGrab, native {backend} {precision}): kept {cm3:.0f} cm³ "
                 f"in {timings['deskull']:.2f}s.", refresh=True)
        else:
            _log("No skull removal: the input CT is used as it is (it must already be deskulled).")
        run_on_volume(vol_array, input_volume)

        logging.info("DBS lead segmentation finished")

    run_segmentation_on_volume = segment

    # ---- through the LeadSeg engine (the module is in a LeadSeg zip)

    _engine_runs: dict = {}  # CT node ID → {"dir", "ct", "deskulled"} of its last engine run (for the lead model)

    @staticmethod
    def _engine_ct_file(volume_node, work_dir: str) -> str:
        """The CT as a NIfTI file for the command line: the file it was loaded from, else exported."""
        path = volume_file_path(volume_node)
        if path.lower().endswith((".nii", ".nii.gz")):
            return path
        path = os.path.join(work_dir, "ct.nii.gz")
        if not slicer.util.exportNode(volume_node, path):
            raise RuntimeError(f"Failed to export the input volume to {path}")
        return path

    @staticmethod
    def _load_label_into(path: str, target_node, like_node) -> None:
        """Put the label file ``path`` (written by the command line on the CT file's grid) into ``target_node``.
        Loaded through Slicer like the CT itself, so it lines up whatever voxel order Slicer chose."""
        loaded = slicer.util.loadLabelVolume(path, {"show": False})
        try:
            array = slicer.util.arrayFromVolume(loaded).astype(np.uint8)
            if array.shape != slicer.util.arrayFromVolume(like_node).shape:
                raise RuntimeError(f"{os.path.basename(path)} is not on the CT's grid.")
            with DBSLeadSegmentWidget._render_blocker():
                slicer.util.updateVolumeFromArray(target_node, array)
                target_node.CopyOrientation(loaded)
                if target_node.GetNumberOfDisplayNodes() == 0:
                    target_node.CreateDefaultDisplayNodes()
                display_node = target_node.GetDisplayNode()
                if display_node:
                    display_node.SetVisibility(True)
                    set_visibility_2d = getattr(display_node, "SetVisibility2D", None)
                    if callable(set_visibility_2d):
                        set_visibility_2d(True)
        finally:
            slicer.mrmlScene.RemoveNode(loaded)

    def _segment_with_engine(self, engine, input_volume, output_label, *, model_filename, probability_threshold,
                             apply_preprocessing, use_mindgrab, slice_axis, gap_fill, gap_fill_tolerance,
                             gap_fill_hu_check, gap_fill_min_hu, hole_fill, log, progress) -> None:
        engine.ready(log)
        if not apply_preprocessing or slice_axis != 0:
            log("Note: the LeadSeg engine always uses the training preprocessing and axial slices "
                "(a CT stored in another orientation is reordered first); 'Preprocessing' and 'Slice axis' do not apply.")
        folds = ",".join(str(f) for f in ENSEMBLE_FOLDS) if is_ensemble_selection(model_filename) else str(fold_of(model_filename))
        old = self._engine_runs.pop(input_volume.GetID(), None)
        if old:
            shutil.rmtree(old["dir"], ignore_errors=True)
        work = tempfile.mkdtemp(prefix="leadseg_slicer_")
        ct_path = self._engine_ct_file(input_volume, work)
        args = [ct_path, "--out", work, "--folds", folds, "--threshold", repr(float(probability_threshold)),
                "--gap-tolerance", str(int(gap_fill_tolerance)), "--gap-min-hu", repr(float(gap_fill_min_hu))]
        if use_mindgrab:
            args.append("--save-deskulled")
        else:
            args.append("--no-deskull")
        if not hole_fill:
            args.append("--no-hole-fill")
        if not gap_fill:
            args.append("--no-gap-fill")
        if not gap_fill_hu_check:
            args.append("--no-gap-hu-check")
        stage = {"segmenting": False}

        def on_progress(fraction: float, message: str) -> None:
            # The engine reports deskulling and segmenting each from 0 to 1: deskull 2–15 %, segmenting 15–95 %,
            # then loading the mask into Slicer.
            if "skull" not in message.lower():
                stage["segmenting"] = True
            progress(15 + 80 * fraction if stage["segmenting"] else 2 + 13 * fraction, message)

        device = engine_device()
        try:
            engine.run(args + ["--device", device], log, on_progress)
        except RuntimeError as e:
            if device == "cpu":
                raise
            log(f"The {device} device failed ({e}); running on the CPU instead.")
            stage["segmenting"] = False
            engine.run(args + ["--device", "cpu"], log, on_progress)
        base = _strip_image_extension(os.path.basename(ct_path)) or os.path.basename(ct_path)
        progress(97, "Loading mask…")
        self._load_label_into(os.path.join(work, f"{base}{SEGMENTATION_SUFFIX}.nii.gz"), output_label, input_volume)
        deskulled = os.path.join(work, f"{base}_deskulled.nii.gz")
        self._engine_runs[input_volume.GetID()] = {
            "dir": work, "ct": ct_path, "deskulled": deskulled if os.path.isfile(deskulled) else ""}

    def _fit_lead_model_with_engine(self, engine, mask_node, ct_node, output_node, diameter_mm: float, log,
                                    lead_type: str = "") -> list:
        """The engine's lead model for the current mask (edits included), on the deskulled CT of the last run."""
        engine.ready(log)
        run = self._engine_runs.get(ct_node.GetID(), {})
        work = tempfile.mkdtemp(prefix="leadseg_slicer_lead_")
        try:
            ct_file = run.get("deskulled") or run.get("ct") or self._engine_ct_file(ct_node, work)
            base = _strip_image_extension(os.path.basename(ct_file)) or os.path.basename(ct_file)
            mask_file = os.path.join(work, f"{base}{SEGMENTATION_SUFFIX}.nii.gz")
            save_mask_like_reference(mask_node, mask_file, ct_file)  # on the CT file's own grid
            # a named lead type (its own diameter) by name, so the engine logs and records it; Custom as the diameter
            lead = lead_type if LEAD_MODELS.get(lead_type) == float(diameter_mm) else f"{float(diameter_mm):.4g}"
            engine.run([ct_file, "--out", work, "--skip-existing", "--no-deskull", "--lead", lead], log, None)
            self._load_label_into(os.path.join(work, f"{base}{LEAD_MODEL_SUFFIX}{SEGMENTATION_SUFFIX}.nii.gz"),
                                  output_node, ct_node)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        return []


class DBSLeadSegmentTest(ScriptedLoadableModuleTest):
    def setUp(self):
        slicer.mrmlScene.Clear()

    def runTest(self):
        self.setUp()
        self.test_preprocess_slice()
        self.test_preprocess_slice_batch_vectorized_matches_per_slice()
        if torch is not None:  # the stand-alone PyTorch pipeline
            self.test_ensemble_mean_probability_threshold()
            self.test_inference_uses_training_orientation()
        self.test_single_mask_path()
        self.test_lead_model_fit()
        self.test_las_reorder_every_orientation()
        self.test_leadseg_engine()
        self.test_find_batch_ct_files()
        self.test_gap_fill_fills_single_missing_slice()
        self.test_gap_fill_ignores_two_slice_gap()
        self.test_gap_fill_hu_check_blocks_low_hu()
        self.test_hole_fill_fills_weak_slice()
        self.test_postprocess_defaults_match_plain_threshold()

    @staticmethod
    def _two_lead_stack(n_slices: int = 7) -> np.ndarray:
        """(N, 32, 32) mask with two separate vertical 2x2 'leads' through every slice."""
        mask = np.zeros((n_slices, 32, 32), dtype=np.uint8)
        mask[:, 8:10, 8:10] = 1  # lead A
        mask[:, 20:22, 20:22] = 1  # lead B
        return mask

    def test_gap_fill_fills_single_missing_slice(self):
        mask = self._two_lead_stack()
        mask[3, 8:10, 8:10] = 0  # lead A missing on one interior slice
        mask[0, 20:22, 20:22] = 0  # lead B missing on the first slice: an edge, must stay empty
        original = mask.copy()
        out, added, slices = fill_single_slice_gaps(mask, gap_tol=1)

        self.assertTrue(out[3, 8:10, 8:10].all(), "missing lead A slice must be filled")
        self.assertEqual(slices, [3])
        self.assertGreater(added, 0)
        self.assertTrue((out >= original).all(), "predicted voxels must never be removed")
        np.testing.assert_array_equal(out[:, 18:24, 18:24], original[:, 18:24, 18:24])  # lead B unchanged
        np.testing.assert_array_equal(out[0], original[0])  # edge slices untouched
        np.testing.assert_array_equal(out[-1], original[-1])
        # Fill stays local to lead A (its 2x2 footprint dilated by gap_tol): nothing between the leads.
        self.assertFalse(out[3, 11:20, :].any() or out[3, :, 11:20].any(), "no bridging between leads")
        from scipy import ndimage

        _, n_components = ndimage.label(out[3], structure=np.ones((3, 3)))
        self.assertEqual(n_components, 2, "slice 3 must contain two separate leads after filling")

    def test_gap_fill_ignores_two_slice_gap(self):
        mask = self._two_lead_stack()
        mask[3:5, 8:10, 8:10] = 0  # two consecutive missing slices
        out, added, slices = fill_single_slice_gaps(mask, gap_tol=1)
        np.testing.assert_array_equal(out, mask)
        self.assertEqual((added, slices), (0, []))

    def test_gap_fill_hu_check_blocks_low_hu(self):
        mask = self._two_lead_stack()
        mask[3, 8:10, 8:10] = 0
        hu = np.full(mask.shape, 3000.0, dtype=np.float32)  # metal everywhere ...
        hu[3, 6:12, 6:12] = 40.0  # ... except soft tissue where the gap would be filled
        out, added, _ = fill_single_slice_gaps(mask, gap_tol=1, allowed=hu >= DEFAULT_GAP_FILL_MIN_HU)
        np.testing.assert_array_equal(out, mask)
        self.assertEqual(added, 0)
        out_ok, added_ok, _ = fill_single_slice_gaps(mask, gap_tol=1, allowed=np.ones(mask.shape, dtype=bool))
        self.assertTrue(out_ok[3, 8:10, 8:10].all())
        self.assertGreater(added_ok, 0)

    def test_hole_fill_fills_weak_slice(self):
        """A slice where one lead is missing is filled from bright metal on the line between its neighbours."""
        mask = np.zeros((20, 32, 32), dtype=np.uint8)
        mask[:, 8:10, 8:10] = 1
        mask[10] = 0  # lead missing on one slice
        ct = np.zeros(mask.shape, dtype=np.float32)
        ct[:, 8:10, 8:10] = 3000.0  # the metal is still there
        out, added, slices = fill_lead_holes(mask, np.zeros(mask.shape, dtype=bool), ct, (1.0, 0.5, 0.5))
        self.assertTrue(out[10, 8:10, 8:10].all())
        self.assertEqual((added, slices), (4, [10]))
        self.assertTrue((out >= mask).all(), "predicted voxels must never be removed")

    def test_postprocess_defaults_match_plain_threshold(self):
        """Both options off → identical to the previous per-batch thresholding; gap fill alone adds only fills."""
        rng = np.random.default_rng(1)
        prob = rng.random((6, 24, 24), dtype=np.float32)
        prob[rng.random(prob.shape) < 0.02] = 1.0
        plain = postprocess_mask_batch(prob, DEFAULT_PROBABILITY_THRESHOLD)
        off, stats = postprocess_probability_stack(
            prob, threshold=DEFAULT_PROBABILITY_THRESHOLD, use_hole_fill=False, use_gap_fill=False
        )
        np.testing.assert_array_equal(off, plain)
        self.assertEqual(stats["threshold_voxels"], int(plain.sum()))
        on, stats_on = postprocess_probability_stack(prob, threshold=DEFAULT_PROBABILITY_THRESHOLD, use_hole_fill=False)
        self.assertTrue((on >= plain).all())
        self.assertEqual(int(on.sum()), int(plain.sum()) + stats_on["gap_fill_added_voxels"])

    def test_inference_uses_training_orientation(self):
        """The model sees each slice transposed (training orientation) and probabilities come back un-transposed."""
        seen = {}

        class RowMarker(torch.nn.Module):  # logit +20 on row 0 of whatever image it is given, else -20
            def forward(self, x):
                seen["shape"] = tuple(x.shape)
                out = torch.full_like(x, -20.0)
                out[..., 0, :] = 20.0
                return out

        stack = np.zeros((2, 4, 6), dtype=np.float32)  # non-square, so a missing transpose would also fail on shape
        probs = DBSLeadSegmentLogic().run_batched_inference(
            [RowMarker()], stack, device=torch.device("cpu"), batch_size=2, log_callback=None
        )
        self.assertEqual(seen["shape"], (2, 1, 6, 4))  # model got (I, J)
        self.assertEqual(probs.shape, stack.shape)
        self.assertTrue((probs[:, :, 0] > 0.99).all())  # model row 0 == Slicer column 0
        self.assertTrue((probs[:, :, 1:] < 0.01).all())

    def test_leadseg_engine(self):
        """In a LeadSeg zip: the command line is found, runs under Node, and its ONNX folds fill the model menu."""
        engine = LeadSegEngine.find()
        if engine is None:
            logging.info("No LeadSeg engine around this module: the PyTorch pipeline is used.")
            return
        self.assertIn(ENSEMBLE_MODEL_LABEL, engine_model_entries(engine.script))
        node, version = find_node()
        self.assertIsNotNone(node, version)
        if leadseg_installed(engine.script):
            engine.node = node
            lines = []
            engine.run(["--help"], lines.append, None)
            self.assertTrue(any("--progress-lines" in line for line in lines))

    def test_las_reorder_every_orientation(self):
        """Any of the 48 storage orientations is reordered to LAS without changing a voxel, and back exactly."""
        import itertools
        size, spacing = (3, 4, 5), (0.4, 0.5, 2.0)  # LAS (I, J, K) size and mm; all different
        x, y, z = np.meshgrid(*[np.arange(n) for n in size], indexing="ij")
        las = np.transpose(100.0 * x + 10.0 * y + z)  # (K, J, I); each voxel holds its own LAS position
        for perm in itertools.permutations(range(3)):  # stored IJK axis a holds RAS axis perm[a] ...
            for sign in itertools.product((-1, 1), repeat=3):  # ... pointing along sign[a]
                m = np.zeros((4, 4))
                m[3, 3] = 1
                for a, w in enumerate(perm):
                    m[w, a] = sign[a] * spacing[w]
                # the stored (K, J, I) array: LAS array with axes flipped and permuted
                arr = np.transpose(las)  # (I, J, K) LAS
                arr = np.flip(arr, [w for w in range(3) if sign[perm.index(w)] != _LAS_SIGN[w]])
                arr = np.transpose(arr, perm)  # stored (I, J, K)
                stored = np.ascontiguousarray(np.transpose(arr))  # (K, J, I)
                code = orientation_code(m)
                plan = LasReorder.plan(m)
                if code == "LAS":
                    self.assertIsNone(plan)
                    continue
                self.assertEqual(plan.source, code)
                np.testing.assert_array_equal(plan.to_las(stored), las, err_msg=code)
                np.testing.assert_allclose(plan.spacing_kji(), spacing[::-1])
                self.assertEqual(orientation_code(plan.las_ijk_to_ras), "LAS")
                np.testing.assert_array_equal(plan.to_stored(plan.to_las(stored)), stored, err_msg=code)

    def test_lead_model_fit(self):
        """A tilted, bloomed synthetic lead: centre line recovered, tip at the metal end, true-size tube inside."""
        shape, sp = (60, 64, 64), (0.6, 0.5, 0.5)  # (K, J, I) voxels and mm
        K, J, I = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
        z, y, x = K * sp[0], J * sp[1], I * sp[2]
        cy, cx = 16.0 + 0.0 * z, 10.0 + 0.25 * z  # true centre line (mm), tilted in x
        r = np.hypot(y - cy, x - cx)
        ct = np.full(shape, 30.0, dtype=np.float32)
        metal = (r <= 0.9) & (z >= 3) & (z <= 27.0)  # metal ends at z = 27 mm (deep end = high K)
        ct[metal] = 3071.0
        mask = ((r <= 1.6) & (z >= 3) & (z <= 28.0)).astype(np.uint8)  # bloomed mask overshoots the tip
        leads = fit_lead_centerlines(mask, ct, sp, tip_at_max_k=True)
        self.assertEqual(len(leads), 1)
        lead = leads[0]
        for zz in (8.0, 15.0, 22.0):
            self.assertLess(abs(np.polyval(lead["px"], zz) - (10.0 + 0.25 * zz)), 0.15)
            self.assertLess(abs(np.polyval(lead["py"], zz) - 16.0), 0.15)
        self.assertLess(abs(lead["z_tip"] - 27.0), 0.7)  # metal end, not the mask end (28 mm)
        tube = rasterize_lead_model(shape, sp, leads, diameter_mm=1.27)
        self.assertGreater(int(tube.sum()), 0)
        self.assertTrue((tube.astype(bool) <= mask.astype(bool)).all())  # thinner than, and inside, the mask
        self.assertLess(int(tube.sum()), int(mask.sum()) // 2)
        flipped = fit_lead_centerlines(mask[::-1].copy(), ct[::-1].copy(), sp, tip_at_max_k=False)[0]
        self.assertLess(abs(flipped["z_tip"] - (shape[0] - 1) * sp[0] + 27.0), 0.7)  # same tip, K reversed
        self.assertEqual(lead_model_path(os.path.join("d", "ct_segmentation.nii.gz")), os.path.join("d", "ct_leadmodel_segmentation.nii.gz"))

    def test_single_mask_path(self):
        """Single-CT mask goes next to the CT and always ends in _segmentation (never re-picked as a CT)."""
        ct = os.path.join("data", "sub-01", "sub-01_postop_ct.nii.gz")
        d = os.path.join("data", "sub-01")
        self.assertEqual(single_mask_path(ct, "sub-01_postop_ct_segmentation"), batch_mask_path(ct))
        self.assertEqual(single_mask_path(ct, "my mask"), os.path.join(d, "my_mask_segmentation.nii.gz"))
        self.assertEqual(single_mask_path(ct, ""), batch_mask_path(ct))

    def test_find_batch_ct_files(self):
        """Recursive, case-insensitive filter; skips our own masks, hidden files and non-images."""
        with tempfile.TemporaryDirectory() as root:
            files = [
                "sub-01/sub-01_ses-postop_CT.nii",
                "sub-01/sub-01_ses-postop_CT_segmentation.nii.gz",  # our output → skipped
                "sub-01/sub-01_T1w.nii.gz",  # no CT in name → skipped by *CT*
                "sub-02/scan_ct.nii.gz",  # lowercase ct still matches
                "sub-03/deep/x_CT.nrrd",
                "sub-04/notes_CT.txt",  # not an image → skipped
                "sub-05/mine_CT_Segmentation.nii.gz",  # our output with user casing → skipped
                "sub-05/edited_CT.seg.nrrd",  # Segment Editor file → skipped
                ".hidden/y_CT.nii",  # hidden folder → skipped
            ]
            for rel in files:
                path = os.path.join(root, rel)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                open(path, "w").close()
            found = [os.path.relpath(p, root) for p in find_batch_ct_files(root, "*CT*")]
            self.assertEqual(
                found, ["sub-01/sub-01_ses-postop_CT.nii", "sub-02/scan_ct.nii.gz", "sub-03/deep/x_CT.nrrd"]
            )
            everything = find_batch_ct_files(root, "*")
            self.assertEqual(len(everything), 4)  # adds the T1w, still skips mask/txt/hidden
            self.assertEqual(
                batch_mask_path(os.path.join(root, "sub-02/scan_ct.nii.gz")),
                os.path.join(root, "sub-02/scan_ct_segmentation.nii.gz"),
            )
            tagged = batch_mask_path(os.path.join(root, "sub-02/scan_ct.nii.gz"), " fold 1/x ")
            self.assertEqual(tagged, os.path.join(root, "sub-02/scan_ct_fold_1x_segmentation.nii.gz"))
            open(tagged, "w").close()  # a tagged output must not be picked up as a CT on the next run
            self.assertNotIn(tagged, find_batch_ct_files(root, "*ct*"))

    def test_preprocess_slice(self):
        x = np.array([[0.0, 100.0], [-500.0, 2000.0]], dtype=np.float32)
        y = preprocess_slice(x)
        self.assertEqual(y.shape, x.shape)
        self.assertFalse(np.isnan(y).any())

    def test_preprocess_slice_batch_vectorized_matches_per_slice(self):
        rng = np.random.default_rng(0)
        slab = rng.standard_normal((5, 64, 64), dtype=np.float32) * 500
        for w in (True, False):
            for z in (True, False):
                ref = np.stack([preprocess_slice(slab[i], w, z) for i in range(5)])
                bat = preprocess_slice_batch(slab, apply_ct_windowing=w, apply_slice_zscore=z)
                np.testing.assert_allclose(ref, bat, rtol=1e-5, atol=1e-5)

    def test_ensemble_mean_probability_threshold(self):
        """Ensemble folds are averaged in probability space, then binarized at the module default."""
        device = torch.device("cpu")
        t_batch = torch.zeros((2, 1, 4, 4))

        def const_logit(value: float):
            """Stand-in for a fold: returns a constant (B, 1, H, W) logit map."""
            return lambda batch: torch.full(
                (batch.shape[0], 1, *batch.shape[2:]), value, dtype=torch.float32
            )

        # Averaging happens after the sigmoid: sigmoid(-2) and sigmoid(+2) are symmetric about 0.5.
        prob = _ensemble_mean_probs([const_logit(-2.0), const_logit(2.0)], t_batch, device, parallel=False)
        self.assertEqual(tuple(prob.shape), (2, 4, 4))
        np.testing.assert_allclose(prob.numpy(), 0.5, rtol=0, atol=1e-6)

        # Folds that agree must average to the single-model probability (no drift from the running sum).
        mean_of_five = _ensemble_mean_probs([const_logit(3.0)] * 5, t_batch, device, parallel=False)
        single = _ensemble_mean_probs([const_logit(3.0)], t_batch, device, parallel=False)
        np.testing.assert_allclose(mean_of_five.numpy(), single.numpy(), rtol=1e-6, atol=1e-6)

        # Thresholding clips to [0, 1] and keeps only probabilities strictly above the threshold.
        probs = np.array([-0.5, 0.0, DEFAULT_PROBABILITY_THRESHOLD, 1.0, 1.5], dtype=np.float64)
        mask = postprocess_mask_batch(probs, DEFAULT_PROBABILITY_THRESHOLD)
        self.assertEqual(mask.dtype, np.uint8)
        np.testing.assert_array_equal(mask, np.array([0, 0, 0, 1, 1], dtype=np.uint8))
