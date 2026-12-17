# Copyright (c) 2026 Md Mahfuzul Haque Gazi
# SPDX-License-Identifier: MIT

"""Frontend: PyTorch -> linalg -> scf hand-off IR. Skipped without torch_mlir."""

import pytest

from oasis.cli import main
from oasis.stages import check_handoff, ops_used

HANDOFF = ["builtin", "func", "scf", "memref", "arith"]


def test_ops_used_parses_custom_and_generic_forms():
    text = """
module {
  func.func @f(%arg0: memref<4xf32>) {
    %c0 = arith.constant 0 : index
    %0, %1 = "foo.bar"(%c0) : (index) -> (f32, f32)
    scf.for %i = %c0 to %c0 step %c0 {
      memref.store %0, %arg0[%i] : memref<4xf32>
    }
    return
  }
}"""
    assert ops_used(text) == {"func.func", "arith.constant", "foo.bar", "scf.for", "memref.store"}
    with pytest.warns(UserWarning, match="foo.bar"):
        check_handoff(text, HANDOFF)


def test_gemm_frontend_e2e(tmp_path):
    pytest.importorskip("torch_mlir")
    out = tmp_path / "gemm"
    assert main(["compile", "gemm", "--out", str(out), "--stop-after", "scf"]) == 0

    assert (out / "inputs.npz").exists() and (out / "golden.npy").exists()

    linalg = (out / "debug" / "00_linalg.mlir").read_text()
    assert "linalg.matmul" in linalg and "tensor<32x32xf32>" in linalg

    # The FX graphs before and after decomposition are logged with the export stage.
    log = (out / "logs" / "linalg.log").read_text()
    assert "torch.ops.aten.matmul.default" in log and "torch.ops.aten.mm.default" in log

    scf = (out / "debug" / "03_scf.mlir").read_text()
    check_handoff(scf, HANDOFF, ["math.sqrt"])
    ops = ops_used(scf)
    assert {"scf.for", "memref.load", "memref.store", "arith.mulf", "arith.addf"} <= ops
    # a, b, then C written in place as the last argument; no temporary buffers.
    sig = "func.func @forward(" + ", ".join(f"%arg{i}: memref<32x32xf32>" for i in range(3)) + ")"
    assert sig in scf
    assert "memref.alloc" not in scf


@pytest.mark.parametrize(
    "bench",
    ["relu", "ffnn", "gelu", "embedding_lookup", "attention", "transformer_block"],
)
def test_ported_benchmarks_reach_handoff(bench, tmp_path):
    """From-Algorithm-to-RTL benchmarks lower to scf/memref/arith."""
    pytest.importorskip("torch_mlir")
    out = tmp_path / bench
    assert main(["compile", bench, "--out", str(out), "--stop-after", "scf"]) == 0
    handoff = (out / "debug" / "03_scf.mlir").read_text()
    check_handoff(
        handoff, HANDOFF, ["math.sqrt", "math.rsqrt", "math.exp", "math.erf", "cf.assert"]
    )
    if bench == "transformer_block":
        assert "xf64" not in handoff  # Scalar constant narrowing happens in backend legalization.


def test_handoff_only_allows_supported_math():
    source = "module {\n %r = math.rsqrt %x : f32\n}"
    with pytest.warns(UserWarning, match="math.rsqrt"):
        check_handoff(source, HANDOFF, ["math.sqrt"])
    check_handoff(source.replace("math.rsqrt", "math.sqrt"), HANDOFF, ["math.sqrt"])
