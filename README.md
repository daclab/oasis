<!--
Copyright (c) 2026 Md Mahfuzul Haque Gazi
SPDX-License-Identifier: MIT
-->

# OASIS

**Open Infrastructure for Automated Synthesis of AI Models to Hardware**

OASIS is an open-source compiler that lowers PyTorch models to synthesizable RTL for FPGAs and ASICs. It is built on [MLIR](https://mlir.llvm.org/) and [CIRCT](https://circt.llvm.org/), and it keeps the whole flow inside a multi-level IR stack instead of handing generated C/C++ to a high-level synthesis (HLS) tool. The project aims to give users with little or no hardware optimization experience a simple, push-button workflow for turning AI models into optimized hardware accelerators.

> **Status: early development (v0.4.0).** GEMM, ReLU, FFNN, and K3MM small-size RTL simulations passed against PyTorch using Verilator 5.052 on 2026-10-09. Yosys is the default synthesis backend and exports a gate-level netlist; Vivado is selectable with `--synth-tool vivado`. Netlist simulation remains pending. Interfaces and pass pipelines will change.
> v0.4.0 adds f32 LayerNorm using Berkeley HardFloat square root and division, and enables the pre-LayerNorm transformer block. Both small RTL benchmarks passed against PyTorch with the v0 pipeline and Verilator 5.052 on 2026-12-15.

---

## Pipeline

![OASIS compiler flow from AI frameworks through tensor IR, MLIR optimization, hardware-aware lowering, CIRCT, and RTL to FPGA and ASIC hardware, with verification and optimization feedback.](assets/oasis-flow.png)

Research overview from [DAC Lab](https://daclab.github.io/research.html). The figure shows the broader research vision; the current implementation accepts PyTorch models.

OASIS exports the Yosys netlist as `synth/netlist.v`. The current Vivado script generates a netlist internally and saves utilization and timing reports; netlist export is not yet enabled.

## Requirements

| Dependency | Version pinned | Used for |
|---|---|---|
| Linux, Python 3.11 (conda) | Ubuntu 22.04, Python 3.11.17 | everything |
| torch-mlir (nightly wheel) + PyTorch nightly | torch-mlir 20261001, torch 2.15.0.dev20261002+cpu, torchvision 0.30.0.dev20261002+cpu | frontend (the wheel bundles its own LLVM/MLIR) |
| CIRCT, with its bundled LLVM/MLIR | CIRCT `a8cf045b3`, LLVM submodule `f091be6d53e4` (22.0.0git) | `circt-opt`, `circt-translate`; LLVM/MLIR for building `oasis-opt` |
| Calyx compiler | commit `3e595cef` (0.7.1) | Calyx to SystemVerilog |
| CMake ≥ 3.20, Ninja, a C++17 compiler | CMake 3.22.1, Ninja 1.10.1, GCC 11.4.0 | building CIRCT and `oasis-opt` |
| AMD Vivado (optional) | 2023.2 | synthesis; xsim as an alternative simulator |
| Yosys (optional) | 0.58+80 (`37875fded`) | open-source synthesis (cell counts, gate-level netlist), `[fpga] synth_tool = "yosys"` |
| Verilator ≥ 5 | 5.052 | simulation (`conda install -n oasis -c conda-forge verilator`) |

## Installation

### 1. Python environment and torch-mlir

```bash
git clone <this repository> ~/OASIS     # for config/constraints.txt; installed in step 4
conda create -n oasis python=3.11
conda activate oasis
pip install --pre -c ~/OASIS/config/constraints.txt torch-mlir torchvision \
  --extra-index-url https://download.pytorch.org/whl/nightly/cpu \
  -f https://github.com/llvm/torch-mlir-release/releases/expanded_assets/dev-wheels
```

The torch-mlir wheel performs frontend export and standard lowering. OASIS's
C++ math and embedding legalization runs in the first backend stage using
`oasis-opt`, built in step 4. The toolchains exchange textual MLIR files.

### 2. CIRCT (with LLVM/MLIR)

CIRCT ships LLVM as a submodule. Build LLVM/MLIR first, then CIRCT (this takes a while):

```bash
git clone https://github.com/llvm/circt.git ~/circt
cd ~/circt
git checkout a8cf045b3bffe224e0b9c5439923ee0fa3bb5936   # pinned in config/versions.toml
git submodule update --init      # LLVM at f091be6d53e447391ca23142cf9d49b2654116d7

# LLVM + MLIR
mkdir -p llvm/build && cd llvm/build
cmake -G Ninja ../llvm \
  -DLLVM_ENABLE_PROJECTS=mlir \
  -DLLVM_TARGETS_TO_BUILD=host \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DCMAKE_BUILD_TYPE=Release
ninja

# CIRCT
cd ~/circt && mkdir -p build && cd build
cmake -G Ninja .. \
  -DMLIR_DIR=$HOME/circt/llvm/build/lib/cmake/mlir \
  -DLLVM_DIR=$HOME/circt/llvm/build/lib/cmake/llvm \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DCMAKE_BUILD_TYPE=Release
ninja
```

This gives `~/circt/build/bin/{circt-opt,hlstool,circt-translate}` and the LLVM/MLIR build in `~/circt/llvm/build`.

### 3. Calyx

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh   # if Rust is not installed
git clone https://github.com/calyxir/calyx.git ~/calyx
cd ~/calyx
git checkout 3e595cefd8d4f47c4e9b51feae56651b1874ee94   # pinned in config/versions.toml
cargo build --release            # binary: ~/calyx/target/release/calyx
```

OASIS also needs the repository path itself, because the Calyx primitives live there (`calyx -l ~/calyx`).

### 4. OASIS

```bash
cd ~/OASIS                       # cloned in step 1
pip install -c config/constraints.txt -e ".[dev]"   # installs the `oasis` command into the conda env

# oasis-opt (C++), built against CIRCT's LLVM/MLIR
cmake -G Ninja -S . -B build/cmake \
  -DMLIR_DIR=$HOME/circt/llvm/build/lib/cmake/mlir \
  -DLLVM_EXTERNAL_LIT=$HOME/circt/llvm/build/bin/llvm-lit
ninja -C build/cmake                  # → build/cmake/bin/oasis-opt
ninja -C build/cmake check-oasis      # C++ pass tests
```

### 5. Tell OASIS where the tools are

```bash
cp config/toolchain.local.toml.example config/toolchain.local.toml
# edit the paths: circt-opt, circt-translate, calyx, calyx_lib, and Vivado if you have it
oasis tools                      # shows how every tool resolves; anything "NOT FOUND" needs a path
```

`config/toolchain.local.toml` is machine-specific and not committed. Any entry can also be set with an environment variable, e.g. `OASIS_CIRCT_OPT=/path/to/circt-opt`.

## Usage

Activate the environment first (`conda activate oasis`) and run from the repository root.

| Command | What it does |
|---|---|
| `oasis list` | List the benchmarks and their input sizes |
| `oasis compile gemm` | PyTorch → RTL (`10_design.sv`), every stage's IR, testbench, simulation scripts, and selected-backend synthesis scripts |
| `oasis compile gemm --size medium` | Same, with another input size from `models/data.py` |
| `oasis compile gemm --sim` | ...then simulate (Verilator) and compare with PyTorch |
| `oasis compile gemm --sim --simulator xsim` | Same, simulating with Vivado xsim (slower; shows undefined `x` values, useful for debugging) |
| `oasis compile gemm --synth` | ...then run synthesis and report it (`--syn` also works): Vivado gives LUT/FF/DSP/BRAM, WNS, Fmax; Yosys gives cell counts |
| `oasis compile gemm --sim --synth` | Both (same as `oasis run gemm`) |
| `oasis compile gemm --no-tb` | Compile only, no testbench |
| `oasis compile gemm --no-dump-all` | Keep only the files later stages need |
| `oasis compile gemm --stop-after scf` | Stop after a named stage (e.g. only the frontend) |
| `oasis tb gemm` | Regenerate the testbench, simulation scripts, and selected-backend synthesis RTL and scripts |
| `oasis check gemm` | Compare an existing simulation's output with PyTorch |
| `oasis report gemm` | Re-read existing simulation/synthesis results and print the summary |
| `oasis tools` | Show where every external tool resolves |

The simulation and synthesis runs can also be started by hand. `oasis compile` prints the exact commands:

```bash
bash out/gemm_small/sim/run_verilator.sh && oasis check gemm     # simulation + check (or run_xsim.sh)
bash out/gemm_small/synth/run_yosys.sh   && oasis report gemm    # default synthesis + report
```

**Synthesis supports both Yosys and Vivado.** Use `oasis compile ffnn --synth --synth-tool yosys` or `--synth-tool vivado`. Yosys exports a netlist and resource counts; Vivado produces utilization and timing reports.

### Results

All outputs of a run go to `out/<benchmark>_<size>/`:

| Path | Contents |
|---|---|
| `10_design.sv` | Final simulation RTL with correctness repairs applied |
| `debug/NN_<stage>.*` | Intermediate MLIR, Calyx and raw Verilog stage dumps |
| `inputs.npz`, `golden.npy` | Inputs and the expected output from PyTorch |
| `sim/` | Testbench, memory files, simulation log (`sim.log`) and simulated output |
| `synth/` | Synthesis RTL and scripts: Vivado (`run_synth.sh`, `utilization.rpt`, `timing.rpt`) or Yosys (`run_yosys.sh`, `stat.json`, `netlist.v`) |
| `report.json` | Summary: cycles, check result, resources, timing |
| `logs/` | The command and output of each stage; `logs/linalg.log` also holds the FX graph before and after decomposition |

## Benchmarks

Use `oasis list` to see all registered benchmarks and sizes.

| Benchmark | Data type | Description | Status |
|---|---|---|---|
| `relu` | f32 | ReLU(x + y), 1×3×10×10 | **PASS** |
| `gemm` | f32 | `C = A @ B`; 32×32 (`small`), PolyBench MEDIUM (`medium`) | **PASS** |
| `k3mm` | f32 | PolyBench 3mm: `G = (A @ B) @ (C @ D)`; `small` 16–24, PolyBench MEDIUM (`medium`) | **PASS** |
| `gelu` | f32 | PyTorch default GELU through an f32 erf approximation | **PASS** |
| `embedding_lookup` | i64, f32 | Runtime token embedding lookup with guarded addresses | **PASS** |
| `padding_softmax` | f32 | Runtime key padding mask and softmax | **PASS** |
| `ffnn` | f32 | Linear 64→48, ReLU, Linear 48→4; weights as memories | **PASS** |
| `layer_norm` | f32 | Standalone affine LayerNorm using Berkeley HardFloat, 16 tokens × 32 features | **PASS** |
| `attention` | f32 | Multi-head self-attention, 16 × 32 (`small`) or 64 × 128 (`medium`) | **PASS** |
| `encoder_block` | f32 | Bidirectional self-attention, post-LayerNorm and GELU, 4 × 8 | **PASS** |
| `decoder_block` | f32 | Causal self-attention, encoder cross-attention and GELU, 4 × 8 target and 6 × 8 memory | **PASS** |
| `transformer_block` | f32 | Pre-LayerNorm attention and ReLU feed-forward network with residuals, 16 × 32 (`small`) or 64 × 128 (`medium`) | **PASS** |
| `kv_cache_decode` | f32 | Single-token attention and logits with a four-slot key/value cache | **PASS** |
| `transformer_causal` | f32 | Small pre-LayerNorm transformer with causal attention | **PASS** |
| `resnet_stem` | f32 | ResNet input convolution and activation | **PASS** |
| `resnet_block` | f32 | ResNet residual block | **PASS** |
| `resnet_down` | f32 | ResNet downsampling residual block | **PASS** |
| `resnet_head` | f32 | ResNet classifier head | **PASS** |
| `resnet18` | f32 | Full ResNet-18; 32×32 (`small`) or 224×224 (`large`) input images | **WIP** |
| `tiny_llm` | f32 | Decoder-only LLM: token/position embeddings, 2 causal blocks, LM head; input = token ids | **WIP** |

**PASS** refers to small-size RTL simulation checked against PyTorch. **FAIL** records a saved comparison failure. **WIP** means verification is pending. Recorded v0 pipeline results used Verilator 5.052: GEMM, ReLU, FFNN, and K3MM on 2026-10-09; small attention on 2026-10-21 (0/512 mismatches). The saved small ResNet stem, residual block, and downsampling block checks passed with XSim. Medium attention and attention synthesis remain unverified. Synthesized-netlist simulation remains pending.

On 2026-12-15, the v0 HardFloat builds of small `layer_norm` and `transformer_block` passed Verilator 5.052 with zero mismatches across 512 outputs each. The medium transformer block generated RTL. Its simulation remains unverified.

On 2026-12-15, v0 standalone `gelu` and `embedding_lookup` passed Verilator 5.052 against PyTorch. GELU completed in 59,791 cycles with maximum absolute error 4.77e-7. Embedding lookup completed in 356 cycles with exact output agreement. The small `tiny_llm` generated simulation RTL, synthesis RTL, testbench memory files and run scripts in `out/tiny_llm_guarded/`. Its RTL simulation and synthesis remain unverified.

To rebuild and check the standalone operations:

```bash
for bench in gelu embedding_lookup; do
  oasis compile "$bench" &&
    bash "out/${bench}_small/sim/run_verilator.sh" &&
    oasis check "$bench" || break
done
```

On 2026-12-15, the small encoder and decoder blocks passed the v0 pipeline with Verilator 5.052, with zero mismatches across 32 outputs each. The encoder completed in 263,415 cycles and the decoder in 468,040 cycles. The decoder includes encoder cross-attention.

The frontend hand-off expects builtin, func, scf, memref and arith operations, plus the math and assertion operations consumed by backend legalization. Unexpected operations produce a warning and continue to backend lowering. Reciprocal square root becomes `math.sqrt` followed by f32 division. The Calyx stage invokes `circt-opt --lower-scf-to-calyx`. The earlier hlstool driver invoked this same core conversion but omitted math dialect registration.

The v0 backend maps scalar f32 square root to the Berkeley HardFloat divide/square-root primitive. LayerNorm computes reciprocal square root with a square root followed by f32 division of one by the result. Run `oasis compile layer_norm` to build it independently.

To check the small transformer block against its eager PyTorch output, run from the repository root in the `oasis` environment. The cycle limit below is a simulation budget.

```bash
oasis compile transformer_block --size small
VERILATOR_THREADS=4 CYCLE_LIMIT=100000000 bash out/transformer_block_small/sim/run_verilator.sh
oasis check transformer_block --size small
```

### Model bring-up benchmarks

| Benchmark | Operation | Current status |
|---|---|---|
| `embedding_lookup` | Runtime integer IDs gather rows from an f32 embedding table | Small RTL passed v0 / Verilator 5.052 on 2026-12-15 |
| `gelu` | PyTorch default GELU with an f32 erf approximation | Small RTL passed v0 / Verilator 5.052 on 2026-12-15 |
| `padding_softmax` | Runtime key padding mask followed by softmax | v0 Verilator 5.052 PASS on 2026-12-15 with one guaranteed valid key |

Build with `oasis compile embedding_lookup` or `oasis compile gelu`. Testbench generation validates token IDs against the vocabulary. The generated gather selects row zero for an out-of-range hardware input.

### Adding a benchmark

1. Put the model in `models/<suite>/<name>.py`. The file contains only the `torch.nn.Module` class.
2. Register it in `models/data.py`: the class, its data type, and the input shapes per size. Optionally add constructor arguments per size (`init`), weights as memories (`weights: "args"`) and preparation steps such as BatchNorm folding (`prepare`).
3. Run `oasis compile <name>`.

OASIS generates the inputs from the registered shapes and computes the golden output with PyTorch; the model file never contains inputs or checks.

## Repository layout

```
OASIS/
├── python/oasis/                 the `oasis` command
│   ├── cli.py                    commands: compile, tb, check, report, list, tools
│   ├── config.py                 toolchain + pipeline config loading
│   ├── stages.py                 stage runner, numbered dumps, hand-off check
│   ├── models.py                 benchmark registry loading
│   ├── inputs.py                 seeded input generation
│   ├── verify.py                 golden output (PyTorch) and comparison
│   ├── data.py                   numpy <-> hex memory files
│   ├── report.py                 report.json summary
│   ├── frontend/
│   │   ├── export.py             PyTorch -> linalg (torch-mlir FX importer)
│   │   ├── lower.py              linalg -> scf/memref/arith
│   │   └── prepare.py            BatchNorm folding, weights as kernel arguments
│   └── backend/
│       ├── memmap.py             which Calyx memory holds which argument
│       ├── fixups.py             exact float constants in .futil
│       ├── testbench.py          sim/: tb.sv + memory init files
│       ├── vivado.py             xsim/synthesis scripts, report parsing
│       ├── yosys.py              Yosys synthesis script, stat.json parsing
│       └── templates/            tb.sv, run_verilator.sh, run_xsim.sh, synth.tcl, clocks.xdc, run_synth.sh, synth.ys, run_yosys.sh
├── include/oasis/Transforms/     oasis-opt pass definitions (Passes.td, Passes.h)
├── lib/Transforms/               oasis-opt passes (C++)
├── tools/oasis-opt/              oasis-opt driver
├── models/
│   ├── data.py                   benchmark registry: model, dtype, input shapes
│   ├── polybench/gemm.py
│   ├── nn/                       relu.py, gelu.py, ffnn.py
│   └── cnn/                      resnet18.py, resnet_blocks.py
├── config/
│   ├── toolchain.toml            default tools, FPGA target, simulation settings
│   ├── toolchain.local.toml.example
│   └── pipelines/v0.toml         stages and the passes/flags of each tool
├── tests/                        Python tests (python -m pytest -q)
├── test/                         oasis-opt pass tests (ninja -C build/cmake check-oasis)
├── CMakeLists.txt                oasis-opt build
└── pyproject.toml                Python package and the `oasis` command
```

## Acknowledgments

OASIS builds on LLVM/MLIR, CIRCT, torch-mlir, Calyx, Verilator and Yosys.

OASIS is supported by the National Science Foundation under [Award #2608702](https://www.nsf.gov/awardsearch/showAward?AWD_ID=2608702).

Project investigators:

- **Prof. Md Rubel Ahmed** — Louisiana Tech University, Principal Investigator. [mahmed@latech.edu](mailto:mahmed@latech.edu)
- **Prof. Rickard F Ewetz** — University of Florida, Co-Principal Investigator. [rewetz@ufl.edu](mailto:rewetz@ufl.edu)
- **Prof. Hao Zheng** — University of Central Florida, Co-Principal Investigator. [hao.zheng@ucf.edu](mailto:hao.zheng@ucf.edu)

<!--
## Citation

If you use OASIS in your research, please cite the software using [CITATION.cff](CITATION.cff).
-->

## License

OASIS is released under the MIT License.
