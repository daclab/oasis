# Copyright (c) 2026 Md Mahfuzul Haque Gazi
# SPDX-License-Identifier: MIT

"""Export a PyTorch model to linalg-on-tensors MLIR text with torch-mlir's FX importer."""

from __future__ import annotations

from oasis.stages import StageError


def _layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5, cudnn_enable=True):
    import torch

    if x.dtype != torch.float32:
        return torch.native_layer_norm(x, normalized_shape, weight, bias, eps)[0]
    axes = tuple(range(-len(normalized_shape), 0))
    # Translate each row before summing so a large common offset, including a
    # constant row, cannot accumulate rounding error in the f32 reduction.
    origin = x[(Ellipsis,) + (slice(0, 1),) * len(axes)]
    shifted = x - origin
    centered = shifted - shifted.mean(dim=axes, keepdim=True)
    variance = (centered * centered).mean(dim=axes, keepdim=True)
    result = centered * torch.rsqrt(variance + eps)
    if weight is not None:
        result = result * weight
    if bias is not None:
        result = result + bias
    return result


def export_linalg(model, inputs, func_name: str = "forward") -> tuple[str, str]:
    """(linalg-on-tensors MLIR, FX graphs) for `model` traced with `inputs`.

    The FX graphs are the readable torch.export graph (ATen ops) and the same graph after
    torch-mlir's decompositions, which is what FxImporter turns into MLIR.
    """
    try:
        import torch
        from torch_mlir import fx
        from torch_mlir.extras.fx_decomp_util import get_decomposition_table
    except ImportError as e:
        raise StageError(
            "linalg",
            f"cannot import torch / torch_mlir ({e}). Install the torch-mlir nightly wheel "
            "(see README: Setup).",
        ) from e

    with torch.no_grad():
        # The steps of fx.export_and_import(model, ...), split so the graphs can be logged.
        prog = torch.export.export(model, tuple(inputs), strict=False)
        decompositions = dict(get_decomposition_table())
        decompositions[torch.ops.aten.layer_norm.default] = _layer_norm
        decomposed = prog.run_decompositions(decompositions)
        module = fx.export_and_import(
            decomposed,
            output_type="linalg-on-tensors",
            func_name=func_name,
            decomposition_table={},  # already decomposed
        )
    graphs = (
        "# FX graph from torch.export (ATen ops)\n"
        + prog.graph_module.print_readable(print_output=False)
        + "\n# FX graph after torch-mlir's decompositions (imported by FxImporter)\n"
        + decomposed.graph_module.print_readable(print_output=False)
    )
    return str(module), graphs
