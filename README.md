<p align="center">
  <img alt="Triton AI Compiler logo" src="logo.png" width="200">
</p>

# Triton AI Compiler

<p align="center">
  <strong>The agent client for PTX Gym: it drives an LLM through the loop of
  writing, verifying, and benchmarking PTX for a Triton kernel.</strong>
</p>

<p align="center">
  <img alt="Status: research preview" src="https://img.shields.io/badge/status-research%20preview-orange">
  <img alt="Role: PTX Gym client" src="https://img.shields.io/badge/role-PTX%20Gym%20client-blueviolet">
  <img alt="Task: Triton to PTX" src="https://img.shields.io/badge/task-Triton%20%E2%86%92%20PTX-blue">
  <img alt="Hardware: NVIDIA GPU" src="https://img.shields.io/badge/hardware-NVIDIA%20GPU-76B900">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#quick-run">Quick run</a> ·
  <a href="#agent-options">Agent options</a> ·
  <a href="#run-outputs">Run outputs</a> ·
  <a href="#utilities">Utilities</a>
</p>

## Overview

[PTX Gym](ptx_gym/README.md) is the environment: it fixes the compilation
contract for a kernel, evaluates a candidate PTX against it, and reports
correctness, formal verification, and speed. It does not decide what PTX to
try next.

**This repository is the client.** It is a tool-calling agent for OpenAI,
Anthropic, and OpenRouter models. It prompts a model for PTX, submits each
candidate to PTX Gym, reads back the verdict and the Nsight Compute report,
plans the next edit, and records every candidate it evaluated.

The two are kept separate on purpose: PTX Gym is the benchmark and stays
independent of any agent, while this client is free to change its prompting,
provider, and search strategy. PTX Gym is vendored here as the `ptx_gym`
submodule, so one checkout gives you both.

## Installation

> [!CAUTION]
> Model-generated PTX is untrusted low-level code. Run the agent on isolated,
> non-production machines.

### Install

```bash
git clone --recursive https://github.com/francois141/triton_ai_compiler
cd triton_ai_compiler

uv venv .triton_ai_compiler
source .triton_ai_compiler/bin/activate

uv pip install -r requirements.txt

cd ptx_gym
uv pip install torch numpy
MAX_JOBS=64 uv pip install -e . -v   # builds the patched Triton and ptx_gym
cd ..
```

`MAX_JOBS` caps the parallelism of the Triton build; lower it on smaller
machines.

### AMD GPUs

The agent also runs on AMD GPUs, where it writes AMDGCN assembly instead of
PTX. It was tested on an Instinct MI350X (`gfx950`) with ROCm 7.2. Install the
ROCm build of PyTorch and keep `uv` from replacing it:

```bash
uv pip install -r requirements.txt
uv pip install torch --index-url https://download.pytorch.org/whl/rocm7.2
uv pip uninstall triton-rocm               # it would shadow the patched Triton

cd ptx_gym
# triton_src/requirements.txt without torch, which --no-deps skips below
uv pip install numpy openai anthropic google-genai omegaconf orjson pytest tqdm
MAX_JOBS=64 uv pip install --no-deps -e . -v
cd ..
```

Preview the initial prompt on the target GPU without an API key.

```bash
.venv/bin/python -m agent AddFloat16Kernel --prompt-only
```

The printed directory contains the system prompt, the initial user prompt,
Triton's original `triton_generated.amdgcn.isa` and `template.amdgcn.isa`. The template
keeps the target, kernel entry, argument preload header when present, register
allocation, descriptor and metadata. The marker `; <AMDGCN_BODY>` replaces the
instructions. The prompt also includes the Triton source, argument offsets,
shapes, compile-time constants, LDS budget and launch dimensions.

For verification, install [rocjitsu](https://rocm.github.io/rocm-systems/rocjitsu/building/)
as described below and set your provider key. The static wait check and
simulated race detector run by default.

```bash
.venv/bin/python -m agent SigmoidFloat16Kernel --provider openai \
  --model gpt-6.1-sol --reasoning-effort high --max-tool-rounds 0 --max-budget 10
```

The model supplies just the body in the JSON field `ptx` for both
`launch_verifier` and the initial answer. The agent inserts it into the same
template for each evaluation. PTX Gym assembles the module into an HSACO,
runs the enabled checks, compares outputs with Triton and times correct
candidates. The launch uses
the original tuning configuration and the device's wavefront size. The
verified module is saved as `final_candidate.amdgcn.isa`. Further optimization
rounds edit the complete module. Saved candidate JSON also holds the full
module and can be reused with `--start-json`.

The AMD path skips the NVIDIA PTX and NCU skills and Compute Sanitizer.
Run generated GPU code only in a trusted, isolated environment.
`extract_ptx` writes `triton_generated_ptx/amdgcn/<kernel>.amdgcn.isa`.
The loader also accepts older `.amdgcn` files. See the
[PTX Gym README](ptx_gym/README.md#amd-gpus) for the candidate format.

#### AMD profiling

After a candidate passes verification and benchmarking, the agent runs
`rocprofv3` on a separate launch with the same assembly and tuning configuration.
Both `launch_verifier` and `verify_current_ptx` return the launch dimensions,
register and memory usage, dispatch duration and available hardware counters
in `rocprof_report`. The agent also includes the report in optimization prompts,
evaluation traces and the final JSON. Use the benchmark p50 for speed comparisons.

When available, `rocprofv3-avail` checks which counters can run together.
The agent falls back to fewer counters or just the dispatch trace if needed.
A missing profiler or failed collection appears in the report and leaves the
verification result intact. Use `--disable-profiler` to skip the extra launch.

#### AMD verification

1. [rj_waitcheck](https://rocm.github.io/rocm-systems/rocjitsu/waitcheck/)
   checks the linked HSACO for unresolved memory dependencies by default.
   The model receives the producer, consumer, instruction offsets and
   required counter value for each reported hazard. Counter parity findings
   flag potentially excessive waits for review without rejecting a candidate.
2. The rocjitsu
   [race detector](https://rocm.github.io/rocm-systems/rocjitsu/race-detector/)
   simulates one launch on CPU using the original grid and tuning
   configuration on `gfx942` and `gfx950`. This step can be expensive.
   It checks register and LDS races, including unordered overlapping
   writes to LDS even when both writes store identical values.
   The agent requires a dispatch of the candidate symbol and a complete
   race summary.
3. A hazard, timeout, missing tool or incomplete check stops the candidate
   before native execution. The agent records `sanitizer_report` in its
   evaluation traces and final JSON. Only candidates passing the enabled
   checks proceed to randomized numerical verification and GPU benchmarking.

These checks cover modeled waits and observed register or LDS conflicts.
They do not prove equivalence or check all global memory bounds and
uninitialized reads. `--disable-sanitizer` bypasses both rocjitsu checks
while keeping the numerical comparison.

For a source build with GCC 13, use `emulation/rocjitsu` and `runtimes/api-headers`
from the same [ROCm revision](https://github.com/ROCm/rocm-systems/tree/12e7b45cdf696f3a320ed7e271d6cf7d76af2603/emulation/rocjitsu).
With the checkout in `tmp/rocm-systems`, run the following from the TAIC root.

```bash
uv pip install --python .venv/bin/python ninja
export PATH="$PWD/.venv/bin:$PATH"
cmake -S tmp/rocm-systems/emulation/rocjitsu -B tmp/rj-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DCMAKE_CXX_FLAGS="-Wno-error=maybe-uninitialized" \
  -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG" \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build tmp/rj-build -j 8 --target rj_waitcheck
export RJ_WAITCHECK="$PWD/tmp/rj-build/tools/rj_waitcheck"

# Simulated race check
cmake --build tmp/rj-build -j 8 --target rocjitsu_bin rocjitsu_shared rocjitsu_plugin_race_so
export ROCJITSU_RACECHECK="$PWD/tmp/rj-build/tools/rocjitsu/rocjitsu"
```

Keep the build directory intact when using these paths. For an installation
in the virtual environment, use the paths under `.venv/bin` instead.

#### Verify archived AMD kernels with Revolta

Build the CPU verifier from the local Revolta submodule with Rust and uv.
Run the second command again after editing the Rust sources.

```bash
git submodule update --init revolta
uv sync --frozen --only-group verification --inexact --reinstall-package revolta
```

Run `.venv/bin/python verify_amd.py` for all 24 archived FP16 and FP8 variants.
These cover ReLU, Sigmoid, SiLU, SwiGLU, Softmax, RMSNorm, RoPE, matrix-vector
multiplication, reduction, convolution, matrix multiplication and fused GEMM
with addition and SiLU. Pass operation names to select a subset.

```bash
.venv/bin/python verify_amd.py ReLU Sigmoid SiLU SwiGLU Softmax
.venv/bin/python verify_amd.py RMSNorm
.venv/bin/python verify_amd.py RoPE MatrixVectorMultiplication
.venv/bin/python verify_amd.py ReductionSum Convolution2D
.venv/bin/python verify_amd.py MatrixMultiplication FusedGEMMAddSiLU
```

In a terminal, green means success, yellow marks a partial or inconclusive
verdict, and red marks a failure or an error. Set `NO_COLOR=1` for plain text.
Redirected output is always plain text. The command exits with a nonzero
status if any kernel fails to return both `PASS` and `EQUIVALENT`.

Each check uses the original grid and analyzes only workgroup zero (CTA 0).
This covers 128 features for RoPE, 32 rows of 4,096 terms for matrix-vector
multiplication and four rows of 256 elements for Softmax FP8. RMSNorm checks
one row of 4,096 elements using the exact FP32 encoding of epsilon (`1e-6`).
Revolta supports
the [scaled FP8 matrix instruction](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf#page=64)
for E4M3 inputs with unit scales.

The script copies the archived assembly unchanged to a temporary `.s` file.
Revolta checks data races within the workgroup and compares outputs with the
specification using symbolic finite reals. This does not check hardware
rounding, special input values, timing or races between workgroups.

Each [gfx950 kernel](compiler_results/gfx950/) has a `kernel.launch.json`
with the full grid, block, dynamic LDS allocation, buffers and arguments.
The accompanying `kernel.spec` describes workgroup zero's output, including
strides between noncontiguous writes. For ReductionSum, `zeroed_f32_outputs`
initializes the atomic accumulator to zero for the first 2,048 inputs.
For convolution and GEMM, Revolta compares the paired input indices of each
dot product using a compact representation of strided sequences. Both GEMM
families check all 65,536 outputs of the tile with 4,096 terms per output.

#### Verify AMD real-world kernels

Use the Revolta build above. The MI350X examples in `compiler_results/gfx950`
include 12 operators and a second FlashAttention variant. Run these commands
from the repository root to list them, check a subset, or check the full set.

```bash
.venv/bin/python verify_amd_real_world.py --list
.venv/bin/python verify_amd_real_world.py \
    FracChunkStateForward FracChunkReadoutForward Mamba2ChunkStateForward
.venv/bin/python verify_amd_real_world.py --race-only \
    FlashAttentionNeurIPS2022Forward_1 ForgettingAttentionICLR2025Forward
.venv/bin/python verify_amd_real_world.py LigerSelectiveLogprobForward --liger-target -100
.venv/bin/python verify_amd_real_world.py
```

Each run checks workgroup (0, 0, 0) with the archived grid, block, arguments
and dynamic LDS. The verifier uses symbolic finite reals. A full check needs
both `PASS` and `EQUIVALENT`. For a launch without a formula the script still
attempts the race check. Missing proofs and unsupported instructions make the
command exit with a nonzero status. Use `--race-only` to check synchronization
and memory races without comparing outputs.

The archives use the final candidates where available. Lion, FlashAttention
and FlashSinkhorn use the fastest saved iteration by reported speedup.
FlashAttention also includes candidate 1 from iteration 1 as `_1`. Each
`kernel*.result.json` identifies its source under `traces_amd_to_keep`.
The script copies the archived assembly unchanged to a temporary `.s` file.
The launch files reuse matching formulas under `sm_100a` with AMD tile sizes.
ForgettingAttention follows the archived noncausal Triton launch.

BitDelta's `packed_sign_columns` maps each packed word to 32 rows of the
logical weight matrix, least significant bit first (0 gives −1, 1 gives +1).
FlashSinkhorn checks the source rows written by workgroup zero. Liger reads
its target as an address index. Each check specializes that index to one
label, by default 0. Use `--liger-target` with a label from 0 through 31999
or with `-100` to check the ignored-label branch.

With Revolta `tmp_taic` at `e9494147`, the three kernels in the second command
pass full verification. Both attention variants in the third command pass
race checks. FlashAttention `_1` remains unproved. The full ForgettingAttention
comparison can take more than five minutes. The other eight variants encounter
unsupported instructions, operands or array types, so the full set currently
returns a nonzero status.

#### Verify archived NVIDIA kernels with Revolta

Use the same local Revolta build as above. Each script scans one architecture
under `compiler_results` and checks every PTX variant, including numbered and
`_fixed` files. Run a script without arguments for the whole architecture.
Pass operation names or exact variant names to narrow the selection.

```bash
.venv/bin/python verify_ada.py
.venv/bin/python verify_hopper.py ReLU RoPE ReductionSum
.venv/bin/python verify_hopper.py Convolution2D MatrixMultiplication FusedGEMMAddSiLU
.venv/bin/python verify_hopper.py --list-excluded
.venv/bin/python verify_blackwell.py MatrixMultiplicationFloat16_2_fixed
```

The scripts read thread dimensions and tile sizes from the archived results.
They reuse the common benchmark layouts and formulas in `gfx950` and supply
PTX launch parameters for Ada (`sm_89`), Hopper (`sm_90a`) and Blackwell
(`sm_100a`). FlashAttention, FRAC, Mamba-2 and Lion have their own specifications
under `sm_100a`. Shared memory sizes are derived from the PTX workspace requirements.

For FlashAttention, CTA 0 processes 128 query rows in variant `_1` and 64
in variants `_2` through `_5`. Each row uses all 128 keys. The Blackwell
check covers the attention output and the per-row log-sum-exp (`lse`).
The five archived variants fail exact equivalence on `lse` when converting
from base 2 to natural logarithms with FP32 constants.

Each check covers CTA 0 using symbolic finite reals. It checks synchronization,
memory races and the specified outputs within this block. It does not cover
other blocks, hardware rounding or special floating-point values.
Use `--list-excluded` on any architecture to print each skipped variant and
its reason without running the verifier. The [NVIDIA inventory](NVIDIA_KERNELS.md)
links to the archived PTX files. A failed check, an error or a selection
with no verified kernel gives a nonzero exit status. Original and corrected
variants receive independent verdicts.

On Hopper, Revolta supports dense `wgmma.mma_async` with FP16 or E4M3
inputs, unit input scales and FP32 accumulators. Matrix A can come from
registers or shared memory. The verifier checks register fences, committed
groups and waits across all 128 threads. This model requires shared tiles
published across a full CTA barrier and uniform proxy fences within the
warpgroup since that barrier. Sparse WGMMA is unsupported.

### Environment variables

Set the API key for the provider you use. The GPU tool paths are read by PTX
Gym while it evaluates a candidate.

| Variable | Needed for |
| --- | --- |
| `OPENAI_API_KEY` | `--provider openai` (the default). |
| `ANTHROPIC_API_KEY` | `--provider anthropic`. |
| `OPENROUTER_API_KEY` | `--provider openrouter`. |
| `OPENAI_BASE_URL` | Optional. Points the OpenAI provider at an OpenAI-compatible endpoint. |
| `PTX_MEMORY_SANITIZER` | NVIDIA Compute Sanitizer path. Required on NVIDIA unless disabled. |
| `RJ_WAITCHECK` | AMD static checker executable. Defaults to `rj_waitcheck` on PATH or beside the Python interpreter. |
| `ROCJITSU_RACECHECK` | AMD simulator executable. Defaults to `rocjitsu` on PATH or beside the Python interpreter. Requires the race plugin and GPU profiles. |
| `ROCPROFV3_PATH` | Optional AMD profiler executable. Defaults to `rocprofv3` on PATH. |
| `NCU_PATH` | Path to `ncu`. Without it, planning falls back to source-only hypotheses. |

```bash
export OPENAI_API_KEY=sk-...
export PTX_MEMORY_SANITIZER=$(which compute-sanitizer)
export NCU_PATH=$(which ncu)
```

## Quick start

Check that the GPU, the patched Triton, and the kernel suite work, without
calling any model:

```bash
python run_kernel.py SoftmaxFloat16Kernel                       # verify + benchmark one baseline
```

Compile a kernel with the default provider (OpenAI):

```bash
python -m agent MatrixMultiplicationFloat16
```

The agent starts from Triton's own PTX (`triton_generated_ptx/<kernel>.ptx`),
evaluates it, and then applies small PTX patches, evaluating each one. The
best candidate and the full trace land in `output_traces/`.

Switch provider with `--provider`, and model with `--model`:

```bash
python -m agent MatrixMultiplicationFloat16 --provider anthropic
python -m agent MatrixMultiplicationFloat16 --provider openrouter --model qwen/qwen3-coder
```

| Provider | Default model |
| --- | --- |
| `openai` | `gpt-6-astra` |
| `anthropic` | `claude-opus-4-8` |
| `openrouter` | `google/gemini-3.8-flash` |

On OpenRouter, pick a model that supports both `tools` and `response_format`
(see the [model catalog](https://openrouter.ai/models)); `qwen/qwen3-coder`,
`deepseek/deepseek-v3.2`, and `meta-llama/llama-3.3-70b-instruct` work well.

## Quick run

Run the example matching your GPU from the repository root. Each requires
CUDA tooling that supports its target and the patched Triton/PTX Gym
installation above.

```bash
export PTX_MEMORY_SANITIZER="$(command -v compute-sanitizer)"
export NCU_PATH="$(command -v ncu)"
```

**NVIDIA B200 (Blackwell, `sm_100a`)**

```bash
python -m remeasure_candidate \
  compiler_results/sm_100a/Convolution2DFloat8Kernel/kernel_1.result.json \
  --kernel Convolution2DFloat8Kernel \
  --output output/sm_100a/Convolution2DFloat8Kernel_1.json
```

The B200 archive includes the fastest verified SelectiveLogprob candidates from
the November 7, 2026 rebuttal traces. Neither run produced a final summary.

| Kernel | Run timestamp | Verifier call | Speedup over Triton |
| --- | --- | --- | --- |
| [Forward](compiler_results/sm_100a/LigerSelectiveLogprobForward/kernel.result.json) | `261107222915` | `004` | 2.0905x |
| [Backward](compiler_results/sm_100a/LigerSelectiveLogprobBackward/kernel.result.json) | `261107223747` | `003` | 1.2633x |

For these two results, use PTX Gym revision `a747094e4` to remeasure on a B200.
The archived PTX expects `n_cols` and `temperature` as runtime arguments.
The current kernels treat both as compile-time constants.

**NVIDIA H100 (`sm_90a`)**

```bash
python -m remeasure_candidate \
  compiler_results/sm_90a/Convolution2DFloat8Kernel/kernel.result.json \
  --kernel Convolution2DFloat8Kernel \
  --output output/sm_90a/Convolution2DFloat8Kernel.json
```

**NVIDIA L40S (`sm_89`)**

```bash
python -m remeasure_candidate \
  compiler_results/sm_89/Convolution2DFloat8Kernel/kernel.result.json \
  --kernel Convolution2DFloat8Kernel \
  --output output/sm_89/Convolution2DFloat8Kernel.json
```

## Agent options

### Starting point

| Flag | Behavior |
| --- | --- |
| *(none)* | Ask the model for an initial candidate using the GPU-specific template. |
| `--prompt-only` | Write the initial prompts and assembly artifacts without calling a model. |
| `--start-triton-generated-ptx` | Load previously extracted assembly for this kernel. |
| `--start-json PATH_OR_JSON` | Continue from a saved candidate JSON. Its autotuner metrics are reused, so autotuning is skipped. |


```bash
python -m agent MatrixMultiplicationFloat16 \
  --start-json output_traces/<run>/final_speedup_vs_triton_*.json
```

### Run controls

| Flag | Default | Description |
| --- | --- | --- |
| `--max-tool-rounds` | `3` | Improvement rounds after the initial candidate. Each round may make several tool calls. |
| `--max-repair-attempts` | `2` | Repair attempts per failed candidate. |
| `--max-budget` | none | Stop starting new requests once the run's cost reaches this many USD. |
| `--reasoning-effort` | `max` | OpenAI reasoning effort. |
| `--trace-path` | `output_traces` | Where the per-run trace directory is created. |

### Skills and checks

The OpenAI and Anthropic providers upload the bundled PTX and NCU-report
skills before each run; on OpenRouter the model reads the same files through
local tools.

| Flag | Effect |
| --- | --- |
| `--disable-ptx-skill` | Do not provide the PTX ISA reference skill. |
| `--disable-ncu-skill` | Do not provide the Nsight Compute diagnosis skill. |
| `--disable-profiler` (alias `--disable-ncu-report`) | Skip rocprofv3 on AMD or Nsight Compute on NVIDIA. |
| `--disable-sanitizer` | Skip rocjitsu on AMD or Compute Sanitizer on NVIDIA. |

With an NCU report, improvement plans cite only metrics present in the
report. Without one, the planner proposes one to three hypotheses from the
kernel source, PTX, launch configuration, and benchmark results.

## Run outputs

Each run creates a timestamped directory under `--trace-path` containing:

- Triton's original assembly in `triton_generated.ptx` or `triton_generated.amdgcn.isa`.
- Prompts, model responses, and every evaluated candidate as JSON and assembly
  (tool-call candidates under `tool_output/`).
- The final candidate, with its speedup, latency, `tl.constexpr` values, and
  autotuner configuration.
- `prices.log`: API cost, appended as responses arrive, with a total per
  pipeline. Speedup JSONs also record `run_cost_usd_so_far`.

### Speedup and API cost

Run `.venv/bin/python plot_speedup_cost_frontier.py` to reproduce the 12-panel
grid from GPT-6 runs under `output_traces/`. The script reads nested directories,
so NVIDIA and AMD traces can live in separate folders. Pass another trace root
as the first argument or use `--output-directory` to change the destination.

The PDF and JPEG in `plots/` show the best run for each GPU, kernel and precision.
Each point uses that run's cumulative API cost and its own Triton baseline.
The plot shows gains of at least 1% over the previous displayed point.
`plots/best_speedups.csv` includes smaller gains and leaves missing results blank.
Use `--apply-corrections` for remeasured baselines or `--all-figures` for the
additional paper plots and tables with the full NVIDIA traces.

The [MI350X archive](compiler_results/gfx950/) pairs each best validated AMD
assembly file with its measurement and source trace path. The full traces are
local and excluded from Git.

## Utilities

| Command | Purpose |
| --- | --- |
| `python -m extract_ptx` | Dump TTIR, TTGIR, LLVM IR, and PTX for every kernel into `triton_generated_ptx/{ttir,ttgir,llir,ptx}/`. |
| `python -m remeasure_candidate PATH --kernel NAME --output out.json` | Re-run compile, correctness, and timing for a candidate JSON. |
| `python remeasure_baseline.py` | Remeasure archived Triton baselines and write `correction factor.txt` (fresh p50 / archived p50) to each run directory, used by the speedup plot. |

## Linter

```bash
python -m ruff check --exclude ptx_gym --exclude skills .
```

## License

The [MIT License](LICENSE) covers original Triton AI Compiler code.
[PTX Gym](https://github.com/francois141/ptx_gym/blob/main/LICENSE) also uses MIT.
Third-party code and reference materials remain subject to their original terms.
