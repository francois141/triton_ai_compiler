import argparse
import json
import logging
import math
import sys
from pathlib import Path

import revolta
from verify_amd import KERNELS as REFERENCES
from verify_amd import _verdict

logger = logging.getLogger(__name__)
RESULTS = Path(__file__).resolve().parents[1] / "compiler_results"
# Each pair gives the FP16 and FP8 values, respectively.
SOFTMAX_ROWS = {"sm_90a": (16, 8), "sm_100a": (4, 4)}
GEMV_SHARED = {
    "sm_89": (67584, 55296),
    "sm_90a": (67584, 55296),
    "sm_100a": (135168, 133120),
}
CONV_SHARED = {
    "sm_89": (16384, 24576),
    "sm_90a": (65536, 32768),
    "sm_100a": (19712, 32784),
}
HOPPER_GEMM_SHARED = {
    "MatrixMultiplication": (147456, 86016),
    "FusedGEMMAddSiLU": (147456, 106496),
}
UNSUPPORTED = {
    "BitDeltaNeurIPS2024BatchedMatmul": "bitwise decoding of packed FP16 signs",
    "BitDeltaNeurIPS2024Matmul": "bitwise decoding of packed FP16 signs",
    "Dion2TritonPostOrthogonalize": "input-dependent column addresses in U",
    "FlashSinkhornFusedSchurMatvec": "merging partial log-sum-exp reductions",
    "ForgettingAttentionICLR2025Forward": "online attention with log decay",
    "LigerSelectiveLogprobBackward": "branches on target and gradient values",
    "LigerSelectiveLogprobForward": "input-dependent target column address",
    "MambaICLR2026Forward": "rotary encoding and recurrent updates over 16 chunks",
    "SageAttentionICLR2025": "scaled INT8 attention and FP16 accumulation",
}
ROPE_SPEC = """
dim R; dim D; dim HALF;
array input[R, D]; array cos[R, D]; array sin[R, D]; array output[R, D];
output[r, i] = input[r, i] * cos[r, i] +
    where(i < HALF, -input[r, i + HALF], input[r, i - HALF]) * sin[r, i];
"""


def _operation(path):
    return path.parent.name.partition("Float")[0]


def _skip_reason(path):
    operation = _operation(path)
    arch = path.parents[1].name
    if operation in UNSUPPORTED:
        return UNSUPPORTED[operation]
    if operation in {"GELU", "FusedGEMMAddGELU"}:
        if path.parent.name == "GELUFloat8Kernel" and arch in {"sm_90a", "sm_100a"}:
            return "input-dependent lookup in a 256-entry FP16 table"
        return "approximate erf cannot be verified against the exact GELU formula"
    if operation == "Softmax" and arch == "sm_89":
        return "conditional warp reduction based on the sign of the row maximum"
    if arch == "sm_90a" and path.parent.name == "ReductionSumFloat8Kernel":
        return "mixed E4M3/E5M2 MMA, integer reduction and NaN vote"
    return None


def verify(path):
    arch = path.parents[1].name
    kernel = path.parent.name
    operation = _operation(path)
    fp8 = "Float8" in kernel
    stem = path.stem.removesuffix("_fixed")
    record = json.loads(path.with_name(f"{stem}.result.json").read_bytes())
    launch = record.get("candidate", record)
    block = [launch[f"num_threads_{axis}"] for axis in "xyz"]
    if "Float" not in kernel:
        config = json.loads((path.parent / "kernel.launch.json").read_bytes())
        if config["block"] != block:
            raise ValueError(f"Expected archived block {block}")
        if operation == "FlashAttentionNeurIPS2022Forward" and stem == "kernel_1":
            # Even CTAs compute two adjacent query tiles. Odd CTAs exit.
            config["dims"]["R"] *= 2
        spec = str(path.parent / config.pop("spec"))
        return revolta.verify_kernel(
            path, spec=spec, dims=config.pop("dims"), config=config
        )
    tuning = record["autotune_metrics"]["selected_config"]

    # The benchmarks share tensor layouts and mathematical definitions across ISAs.
    reference = REFERENCES / kernel
    layout = json.loads((reference / "kernel.launch.json").read_bytes())
    spec = str(reference / layout["spec"])
    dims = layout["dims"]
    arrays = layout["arrays"]
    params = [{"ptr": array["name"]} for array in arrays]
    shared = 0
    if operation == "Softmax":
        grid, cols = arrays[0]["shape"]
        params.reverse()
        params.extend({"int": value} for value in (cols, cols, grid, cols))
        spec = str(REFERENCES / "SoftmaxFloat8Kernel" / "kernel.spec")
        dims = {"R": SOFTMAX_ROWS[arch][fp8], "D": cols}
        shared = 16
    elif operation == "RoPE":
        grid = math.prod(arrays[0]["shape"][:-1])
        dims["R"] = 4 if arch == "sm_89" and fp8 else 1
        spec = ROPE_SPEC
    elif operation == "RMSNorm":
        grid = arrays[0]["shape"][0]
        shared = math.prod(block) // 32 * 4
    elif operation == "ReductionSum":
        dims["TILE"] = tuning["block_size"]
        grid = [dims["D"] // dims["TILE"], dims["B"], 1]
        shared = math.prod(block) // 32 * 4
    elif operation == "MatrixVectorMultiplication":
        dims["TM"] = tuning["block_m"]
        grid = dims["M"] // dims["TM"]
        shared = GEMV_SHARED[arch][fp8]
    elif operation == "Convolution2D":
        dims["TILE"] = tuning["block_m"]
        grid = arrays[0]["shape"][0] * dims["OH"] * dims["OW"] // dims["TILE"]
        shared = CONV_SHARED[arch][fp8]
    elif operation in {"MatrixMultiplication", "FusedGEMMAddSiLU"}:
        dims.update(TM=tuning["block_m"], TN=tuning["block_n"])
        grid = [dims["M"] // dims["TM"], dims["N"] // dims["TN"], 1]
        if arch == "sm_90a":
            shared = HOPPER_GEMM_SHARED[operation][fp8]
        elif arch == "sm_100a":
            shared = 196624
        elif kernel != "MatrixMultiplicationFloat16":
            shared = 98304
    else:
        dims["N"] = tuning["block_size"]
        grid = math.prod(arrays[0]["shape"]) // dims["N"]

    config = {
        "kernel": "kernel",
        "grid": grid,
        "block": block,
        "dynamic_shared_bytes": shared,
        "arrays": arrays,
        "params": [*params, {"int": 0}, {"int": 0}],
    }
    if operation == "ReductionSum":
        config["zeroed_f32_outputs"] = ["output"]
    if operation in {"MatrixMultiplication", "FusedGEMMAddSiLU", "Convolution2D"}:
        config["compact_input_dots"] = True
    return revolta.verify_kernel(
        path, spec=spec, config=config, dims=dims, log_level="error"
    )


def verify_variants(name, arch):
    parser = argparse.ArgumentParser(
        description=f"Verify archived {name} PTX on CTA 0."
    )
    parser.add_argument(
        "kernels", nargs="*", help="operation or exact variant names (default: all)"
    )
    parser.add_argument(
        "--list-excluded",
        action="store_true",
        help="list skipped variants and reasons without verifying kernels",
    )
    args = parser.parse_args()
    selected = set(args.kernels)
    paths = sorted((RESULTS / arch).glob("*/kernel*.ptx"))
    if not paths:
        logger.error("No PTX found for %s", arch)
        return 1
    cases = {p.parent.name + p.stem.removeprefix("kernel"): p for p in paths}
    if selected:
        unknown = selected.difference(cases, (_operation(p) for p in paths))
        if unknown:
            logger.error("Unknown kernel for %s: %s", arch, ", ".join(sorted(unknown)))
            return 1
        cases = {
            label: path
            for label, path in cases.items()
            if label in selected or _operation(path) in selected
        }
    width = max(22, max(map(len, cases)))
    if args.list_excluded:
        for label, path in cases.items():
            if reason := _skip_reason(path):
                print(f"{label:<{width}}  {reason}")
        return 0

    print(f"Revolta  |  NVIDIA {name} {arch}  |  CTA 0  |  canonical")
    print(f"{'Kernel':<{width}}  {'Outputs':>7}  {'Races':<7}  Spec")
    print("-" * (width + 30))
    errors = skipped = failed = 0
    for label, path in cases.items():
        try:
            reason = _skip_reason(path)
            if reason:
                print(f"{label:<{width}}  {'-':>7}  {_verdict('SKIP', 7)}  {reason}")
                skipped += 1
                continue
            result = verify(path)
        except (revolta.GraphCheckError, revolta.EquivalenceError) as exc:
            failed += 1
            logger.error(
                "%-*s  %s  %s", width, label, _verdict("FAIL", stream=sys.stderr), exc
            )
            continue
        except (revolta.RevoltaError, OSError, ValueError, KeyError) as exc:
            errors += 1
            logger.error(
                "%-*s  %s  %s", width, label, _verdict("ERROR", stream=sys.stderr), exc
            )
            continue
        outputs = sum(len(indices) for _, indices in result.output_indices)
        if result.race_verdict != "PASS" or result.spec_verdict != "EQUIVALENT":
            failed += 1
        print(
            f"{label:<{width}}  {outputs:>7,}  {_verdict(result.race_verdict, 7)}  "
            f"{_verdict(result.spec_verdict)}"
        )
    verified = len(cases) - skipped - errors - failed
    print(f"{verified} verified, {failed} failed, {skipped} skipped, {errors} errors")
    return int(bool(errors or failed) or not verified)
