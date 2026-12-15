# Copyright (c) 2026 Md Mahfuzul Haque Gazi
# SPDX-License-Identifier: MIT

"""Run frontend MLIR pass lists (linalg-on-tensors -> scf/memref/arith).

Two runners, selected by [frontend].runner in config/toolchain.toml:
  inprocess : torch_mlir.passmanager.PassManager (same LLVM as the exporter)
  mlir-opt  : external mlir-opt built at torch-mlir's pinned LLVM commit (tool key
              `frontend_mlir_opt`)
Never point the frontend at CIRCT's mlir-opt: the two LLVMs are decoupled on purpose.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from oasis.config import Toolchain
from oasis.stages import StageError

PASS_NAME = "oasis-approx-math"


def pipeline_string(passes: list[str]) -> str:
    """Wrap a pass list into a textual pass pipeline anchored on builtin.module."""
    return f"builtin.module({','.join(passes)})"


def _run_torch_passes(mlir_text: str, passes: list[str], stage: str) -> str:
    """Parse `mlir_text`, run `passes` with torch-mlir's PassManager, return the result."""
    try:
        from torch_mlir import ir
        from torch_mlir.passmanager import PassManager
    except ImportError as e:
        raise StageError(stage, f"cannot import torch_mlir ({e})") from e

    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = False
        try:
            module = ir.Module.parse(mlir_text)
            PassManager.parse(pipeline_string(passes)).run(module.operation)
        except Exception as e:  # MLIR raises MLIRError / ValueError with diagnostics
            raise StageError(stage, str(e)) from e
        return str(module)


def run_mlir_opt(mlir_text: str, passes: list[str], stage: str, tool: str, log: Path) -> str:
    """Run `passes` with an external mlir-opt binary."""
    cmd = [tool, f"--pass-pipeline={pipeline_string(passes)}"]
    proc = subprocess.run(cmd, input=mlir_text, capture_output=True, text=True, check=False)
    log.write_text(f"$ {' '.join(cmd)}\n\n{proc.stderr}")
    if proc.returncode != 0:
        diagnostic = proc.stderr.strip().splitlines()
        detail = f": {diagnostic[0]}" if diagnostic else ""
        raise StageError(stage, f"{Path(tool).name} exited with {proc.returncode}{detail}", log)
    return proc.stdout


def run_frontend_passes(
    mlir_text: str, passes: list[str], stage: str, toolchain: Toolchain, log: Path
) -> str:
    """Dispatch to the configured frontend runner."""
    if toolchain.frontend_runner not in ("inprocess", "mlir-opt"):
        raise StageError(stage, f"unknown [frontend].runner '{toolchain.frontend_runner}'")

    def standard_passes(text, names):
        if not names:
            return text
        if toolchain.frontend_runner == "mlir-opt":
            return run_mlir_opt(text, names, stage, toolchain.resolve("frontend_mlir_opt"), log)
        log.write_text(f"inprocess pipeline: {pipeline_string(names)}\n")
        return _run_torch_passes(text, names, stage)

    if PASS_NAME not in passes:
        return standard_passes(mlir_text, passes)

    native = toolchain.resolve("frontend_oasis_opt")
    logs = []
    pending = []
    try:
        for name in passes:
            if name != PASS_NAME:
                pending.append(name)
                continue
            if pending:
                mlir_text = standard_passes(mlir_text, pending)
                logs.append(log.read_text())
                pending.clear()
            mlir_text = run_mlir_opt(mlir_text, [PASS_NAME], stage, native, log)
            logs.append(log.read_text())
        if pending:
            mlir_text = standard_passes(mlir_text, pending)
            logs.append(log.read_text())
    except StageError:
        if log.exists():
            log.write_text("".join([*logs, log.read_text()]))
        raise
    log.write_text("".join(logs))
    return mlir_text
