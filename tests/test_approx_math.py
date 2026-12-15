# Copyright (c) 2026 Md Mahfuzul Haque Gazi
# SPDX-License-Identifier: MIT

"""Check the emitted arithmetic against an independent exponential reference."""

import numpy as np
import pytest

from oasis.config import Toolchain, load_toolchain
from oasis.frontend.lower import run_frontend_passes
from oasis.stages import StageError, check_handoff


def run_native(source, passes, stage):
    from pathlib import Path
    from tempfile import TemporaryDirectory

    toolchain = load_toolchain()
    if not toolchain.available("frontend_oasis_opt"):
        pytest.skip("native frontend optimizer not configured")
    with TemporaryDirectory() as directory:
        return run_frontend_passes(
            source, passes, stage, toolchain, Path(directory) / "frontend.log"
        )


def evaluate_math(values, operation="exp"):
    """Interpret the actual emitted scalar IR over a numpy array of f32 inputs."""
    pytest.importorskip("torch_mlir")
    from torch_mlir import ir

    source = """module { func.func @exp(%x: f32) -> f32 {
      %y = math.exp %x : f32
      return %y : f32
    }}"""
    source = source.replace("math.exp", f"math.{operation}")
    lowered = run_native(source, ["oasis-approx-math"], "test")
    check_handoff(lowered, ["builtin", "func", "arith"])
    with ir.Context():
        module = ir.Module.parse(lowered)
        block = module.body.operations[0].regions[0].blocks[0]
        env = {block.arguments[0]: np.asarray(values, dtype=np.float32)}
        with np.errstate(divide="ignore", over="ignore", invalid="ignore", under="ignore"):
            for op in block.operations:
                name = op.operation.name
                args = [env[value] for value in op.operands]
                if name == "func.return":
                    return env[op.operands[0]]
                if name == "arith.constant":
                    value = np.float32(ir.FloatAttr(op.attributes["value"]).value)
                elif name == "func.call":
                    assert ir.FlatSymbolRefAttr(op.attributes["callee"]).value == "__oasis_sqrt_f32"
                    value = np.sqrt(args[0])
                elif name == "arith.divf":
                    value = args[0] / args[1]
                elif name == "arith.subf":
                    value = args[0] - args[1]
                elif name == "arith.addf":
                    value = args[0] + args[1]
                elif name == "arith.mulf":
                    value = args[0] * args[1]
                elif name == "arith.cmpf":
                    predicate = ir.IntegerAttr(op.attributes["predicate"]).value
                    value = {1: np.equal, 2: np.greater, 4: np.less}[predicate](*args)
                elif name == "arith.select":
                    value = np.where(*args)
                else:
                    pytest.fail(f"unexpected emitted operation: {name}")
                env[op.results[0]] = value


def test_exp_accuracy_and_special_values():
    x = np.concatenate(
        [np.linspace(-104, 88, 100001, dtype=np.float32), [-np.inf, -1e30, -0.0, 0.0]]
    ).astype(np.float32)
    actual = evaluate_math(x)
    expected = np.exp(x.astype(np.float64)).astype(np.float32)
    np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=1e-44)
    assert actual[-1] == actual[-2] == 1.0
    special = evaluate_math([np.inf, 1e30, 89.0, np.nan])
    assert np.isposinf(special[:3]).all()
    assert np.isnan(special[3])


def test_softmax_accuracy():
    rng = np.random.default_rng(17)
    scores = rng.normal(size=(256, 64)).astype(np.float32) * 10
    scores = np.concatenate([scores, np.zeros((1, 64), dtype=np.float32)])
    shifted = scores - scores.max(axis=-1, keepdims=True)
    numerators = evaluate_math(shifted)
    actual = numerators / numerators.sum(axis=-1, keepdims=True)
    expected = np.exp(shifted.astype(np.float64))
    expected /= expected.sum(axis=-1, keepdims=True)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-7)


@pytest.mark.parametrize("size", ["small", "medium"])
@pytest.mark.parametrize("causal", [False, True])
def test_attention_with_emitted_exp(size, causal, monkeypatch):
    torch = pytest.importorskip("torch")
    from oasis.inputs import make_inputs
    from oasis.models import load_benchmark
    from oasis.verify import compare, golden

    bench = load_benchmark("attention", size)
    model = bench.build()
    model.causal = causal
    inputs = make_inputs(bench)
    expected = golden(model, inputs)

    def softmax(scores, dim):
        shifted = scores - scores.max(dim=dim, keepdim=True).values
        numerators = torch.from_numpy(evaluate_math(shifted.numpy()))
        return numerators / numerators.sum(dim=dim, keepdim=True)

    monkeypatch.setattr(torch.nn.functional, "softmax", softmax)
    assert compare(golden(model, inputs), expected, "f32").ok


def test_exp_rejects_unsupported_type():
    pytest.importorskip("torch_mlir")
    with pytest.raises(StageError, match="only scalar f32"):
        run_native(
            "module { func.func @f(%x: f64) -> f64 { %y = math.exp %x : f64 return %y : f64 } }",
            ["oasis-approx-math"],
            "test",
        )


def test_inexact_constant_truncation_is_folded():
    pytest.importorskip("torch_mlir")
    text = run_native(
        "module { func.func @f() -> f32 {"
        " %x = arith.constant 2.8284271247461903 : f64"
        " %y = arith.truncf %x : f64 to f32 return %y : f32 } }",
        ["oasis-approx-math", "canonicalize"],
        "test",
    )
    assert "arith.truncf" not in text
    assert "f64" not in text
    from torch_mlir import ir

    with ir.Context():
        module = ir.Module.parse(text)
        constant = module.body.operations[0].regions[0].blocks[0].operations[0]
        value = ir.FloatAttr(constant.attributes["value"]).value
        assert value == float(np.float32(np.sqrt(8.0)))


def test_external_runner_dispatches_custom_rewrite(tmp_path, monkeypatch):
    pytest.importorskip("torch_mlir")
    from types import SimpleNamespace

    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd[0])
        return SimpleNamespace(returncode=0, stdout=kwargs["input"], stderr="")

    monkeypatch.setattr("oasis.frontend.lower.subprocess.run", run)
    monkeypatch.setattr(Toolchain, "resolve", lambda self, key: self.tools[key])
    log = tmp_path / "frontend.log"
    result = run_frontend_passes(
        "module { func.func @f(%x: f32) -> f32 { %y = math.exp %x : f32 return %y : f32 } }",
        ["canonicalize", "oasis-approx-math", "cse"],
        "test",
        Toolchain(
            frontend_runner="mlir-opt",
            tools={"frontend_mlir_opt": "standard", "frontend_oasis_opt": "native"},
        ),
        log,
    )
    assert calls == ["standard", "native", "standard"]
    assert "math.exp" in result
    assert "oasis-approx-math" in log.read_text()


def test_rsqrt_accuracy_and_special_values():
    # Sample mantissas across every binary32 exponent, including subnormals.
    bits = np.arange(1, 0x7F800000, 4093, dtype=np.uint32)
    values = np.concatenate(
        [
            bits.view(np.float32),
            np.array(
                [np.finfo(np.float32).max, 1e-5, -0.0, 0.0, -1.0, np.inf, -np.inf, np.nan],
                dtype=np.float32,
            ),
        ]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = (1 / np.sqrt(values.astype(np.float64))).astype(np.float32)
    actual = evaluate_math(values, "rsqrt")
    np.testing.assert_allclose(actual, expected, rtol=3e-7, atol=0)
    assert np.signbit(actual[-6]) and not np.signbit(actual[-5])


def test_layer_norm_with_emitted_rsqrt(monkeypatch):
    torch = pytest.importorskip("torch")
    from oasis.frontend.export import _layer_norm
    from oasis.verify import compare

    x = torch.stack(
        [
            torch.full((32,), 1000.3),
            1 + torch.linspace(-1e-4, 1e-4, 32),
            1024 + torch.arange(-16, 16) / 8,
            torch.randn(32, generator=torch.Generator().manual_seed(3)),
        ]
    )
    weight = torch.linspace(0.25, 1.75, 32)
    bias = torch.linspace(-0.2, 0.3, 32)
    expected = torch.nn.functional.layer_norm(x, (32,), weight, bias)
    monkeypatch.setattr(
        torch, "rsqrt", lambda v: torch.from_numpy(evaluate_math(v.numpy(), "rsqrt"))
    )
    actual = _layer_norm(x, (32,), weight, bias)
    assert compare(actual.numpy(), expected.numpy(), "f32").ok


@pytest.mark.parametrize("operation", ["sqrt", "rsqrt"])
def test_hardfloat_root_handoff(operation):
    pytest.importorskip("torch_mlir")
    source = (
        "module { func.func @root(%x: f32) -> f32 { "
        f"%r = math.{operation} %x : f32 return %r : f32 }} }}"
    )
    text = run_native(source, ["oasis-approx-math"], "scf")
    check_handoff(text, ["builtin", "func", "arith"])
    assert "oasis.hardfloat_sqrt" in text
    assert "call @__oasis_sqrt_f32" in text
    assert ("arith.divf" in text) == (operation == "rsqrt")


def test_erf_and_gelu_accuracy():
    import math

    from oasis.verify import compare

    torch = pytest.importorskip("torch")
    x = np.linspace(-16, 16, 32001, dtype=np.float32)
    actual = evaluate_math(x, "erf")
    expected = np.array([math.erf(v) for v in x])
    np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=0)
    y = x * np.float32(0.5) * (1 + evaluate_math(x * np.float32(2**-0.5), "erf"))
    assert compare(y, torch.nn.functional.gelu(torch.from_numpy(x)).numpy(), "f32").ok
