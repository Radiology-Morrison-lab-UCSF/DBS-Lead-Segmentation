"""Export the trained fold checkpoints to ONNX for onnxruntime-web.

    tools/.venv/bin/python tools/python/export_onnx.py            # all folds
    tools/.venv/bin/python tools/python/export_onnx.py --folds 1  # just fold 1

Differences from the PyTorch forward pass (all numerically neutral):
- outputs LOGITS (no sigmoid): the browser applies the sigmoid and the ensemble mean in float32, because
  half precision cannot represent the 0.99999398 operating point (only fp32 models are made);
- the decoder always resizes the upsampled map to the skip connection's size (nearest, as F.interpolate's
  default). When sizes already match that is an identity; keeping it in the graph means
  dynamic H/W also works for in-plane sizes not divisible by 16 (tracing would otherwise bake the branch out).

Writes models/fold{N}.fp32.onnx and models/manifest.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference as ref  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "models"


class ExportUNet(torch.nn.Module):
    """Wraps the U-Net with the same weights; forward identical except the two notes above."""

    def __init__(self, unet):
        super().__init__()
        self.unet = unet

    def forward(self, x):
        u = self.unet
        skips = []
        for layer in u.encoder:
            x = layer(x)
            skips.append(x)
            x = F.max_pool2d(x, kernel_size=2, stride=2)
        x = u.bottleneck(x)
        skips = skips[::-1]
        for i in range(0, len(u.decoder), 2):
            x = u.decoder[i](x)
            skip = skips[i // 2]
            x = F.interpolate(x, size=skip.shape[2:])
            x = torch.cat((skip, x), dim=1)
            x = u.decoder[i + 1](x)
        return u.final_conv(x)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_fp32(model: torch.nn.Module, path: Path) -> None:
    x = torch.randn(2, 1, 512, 512)
    batch, h, w = torch.export.Dim("batch", max=512), torch.export.Dim("h", min=16, max=2048), torch.export.Dim("w", min=16, max=2048)
    try:
        prog = torch.onnx.export(
            model, (x,), dynamo=True, input_names=["input"], output_names=["logits"],
            dynamic_shapes={"x": {0: batch, 2: h, 3: w}}, opset_version=18, external_data=False,
        )
        prog.save(str(path))
    except Exception as e:  # fall back to the TorchScript exporter
        print(f"  dynamo export failed ({type(e).__name__}: {e}); using TorchScript exporter")
        torch.onnx.export(
            model, (x,), str(path), dynamo=False, input_names=["input"], output_names=["logits"],
            dynamic_axes={"input": {0: "batch", 2: "h", 3: "w"}, "logits": {0: "batch", 2: "h", 3: "w"}},
            opset_version=17,
        )
    m = onnx.load(str(path))
    onnx.checker.check_model(m)


def verify(model: torch.nn.Module, path: Path, threshold_logit: float) -> dict:
    """Max |Δlogit| vs torch on random input with a 512 and an odd in-plane size."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = {}
    for shape in ((2, 1, 512, 512), (1, 1, 200, 168), (1, 1, 255, 301)):
        x = torch.randn(*shape)
        with torch.inference_mode():
            ref = model.unet(x).numpy()  # the original PyTorch forward
        got = sess.run(None, {"input": x.numpy()})[0]
        out[f"{shape[2]}x{shape[3]}"] = float(np.abs(got - ref).max())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(1, 6)))
    args = ap.parse_args()

    t = ref.DEFAULT_PROBABILITY_THRESHOLD
    threshold_logit = float(np.log(t / (1 - t)))
    OUT.mkdir(exist_ok=True)
    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"models": {}}

    for fold in args.folds:
        print(f"Fold {fold}: loading model_{fold}.pth")
        model = ExportUNet(ref.load_model(fold)).eval()
        path = OUT / f"fold{fold}.fp32.onnx"
        print(f"  exporting {path.name}")
        export_fp32(model, path)
        err = verify(model, path, threshold_logit)
        print(f"  max |Δlogit| vs torch: {err}")
        manifest["models"][path.name] = {
            "fold": fold, "precision": "fp32", "bytes": path.stat().st_size, "sha256": sha256(path),
            "max_abs_logit_error_random": err,
        }
    manifest["models"] = {k: v for k, v in manifest["models"].items() if v["precision"] == "fp32"}

    manifest["constants"] = {
        "probabilityThreshold": ref.DEFAULT_PROBABILITY_THRESHOLD,
        "gapFillTolerance": ref.DEFAULT_GAP_FILL_TOLERANCE,
        "gapFillMinHu": ref.DEFAULT_GAP_FILL_MIN_HU,
        "holeFillEnabled": ref.DEFAULT_HOLE_FILL_ENABLED,
        "holeFillLowThreshold": ref.DEFAULT_HOLE_FILL_LOW_THRESHOLD,
        "holeMaxGapMm": ref.HOLE_MAX_GAP_MM,
        "holeWeakFraction": ref.HOLE_WEAK_FRACTION,
        "holeRadiusMm": ref.HOLE_RADIUS_MM,
        "holeMinSlices": ref.HOLE_MIN_SLICES,
        "holeNeighbours": ref.HOLE_NEIGHBOURS,
        "modelInputTransposed": ref.MODEL_INPUT_TRANSPOSED,
        "ensembleFolds": list(ref.ENSEMBLE_FOLDS),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
