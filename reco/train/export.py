"""ONNX export and the check that the exported graph computes what the PyTorch module computes."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import torch

OPSET = 17


def export_onnx(
    module: torch.nn.Module,
    example: torch.Tensor,
    path: Path,
    input_name: str,
    output_name: str,
) -> Path:
    """Export a single-input, single-output module with a dynamic batch dimension.

    The module is moved to the CPU and put in eval mode first. The TorchScript-based exporter is
    used because it writes one self-contained file with a fixed opset; the graph is small and has
    no data-dependent control flow.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    module = module.cpu().eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            module,
            (example.cpu(),),
            str(path),
            input_names=[input_name],
            output_names=[output_name],
            dynamic_axes={input_name: {0: "batch"}, output_name: {0: "batch"}},
            opset_version=OPSET,
            do_constant_folding=True,
            dynamo=False,
        )
    return path


def onnx_output(path: Path, input_name: str, output_name: str, value: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    return sess.run([output_name], {input_name: value})[0]


def assert_parity(reference: np.ndarray, exported: np.ndarray, what: str, atol: float = 1e-4) -> float:
    """Largest absolute difference between the PyTorch output and the exported model's output.

    Raises if it exceeds `atol` relative to the scale of the reference: an export that silently
    changes scores would make the offline numbers describe a model that is not the one served.
    """
    assert reference.shape == exported.shape, f"{what}: shape {exported.shape} != {reference.shape}"
    diff = (
        float(np.max(np.abs(reference.astype(np.float64) - exported.astype(np.float64))))
        if reference.size
        else 0.0
    )
    scale = max(1.0, float(np.max(np.abs(reference))) if reference.size else 1.0)
    if not np.isfinite(diff) or diff > atol * scale:
        raise AssertionError(f"{what}: exported model differs from PyTorch by {diff:.3g} (scale {scale:.3g})")
    return diff
