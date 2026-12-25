import json
import logging
import os
import sys
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import revolta

logger = logging.getLogger(__name__)
KERNELS = Path(__file__).resolve().parent / "compiler_results" / "gfx950"
ACTIVATIONS = ("ReLU", "Sigmoid", "SiLU", "SwiGLU", "Softmax")


def verify(kernel):
    folder = KERNELS / kernel
    config = json.loads((folder / "kernel.launch.json").read_bytes())
    spec = folder / config.pop("spec")
    dims = config.pop("dims")

    with TemporaryDirectory() as directory:
        # Revolta selects the AMD frontend by the .s suffix.
        assembly = Path(directory) / "kernel.s"
        copyfile(folder / "kernel.amdgcn.isa", assembly)
        return revolta.verify_kernel(
            assembly, spec=str(spec), config=config, dims=dims, log_level="warn"
        )


def _verdict(label, width=0, *, stream=None):
    text = f"{label:<{width}}"
    if os.getenv("NO_COLOR") or not (stream or sys.stdout).isatty():
        return text
    if label in ("PASS", "EQUIVALENT", "PROVED"):
        color = 32
    elif label in ("FAIL", "ERROR", "NOT_EQUIVALENT"):
        color = 31
    else:
        color = 33
    return f"\033[1;{color}m{text}\033[0m"


def print_results(kernels):
    kernels = tuple(kernels)
    width = max(22, max(map(len, kernels), default=0))
    print("Revolta  |  AMD gfx950  |  CTA 0  |  canonical")
    print(f"{'Kernel':<{width}}  {'Outputs':>7}  {'Races':<7}  Spec")
    print("-" * (width + 30))
    status = 0
    for kernel in kernels:
        try:
            result = verify(kernel)
        except (revolta.RevoltaError, OSError, json.JSONDecodeError) as exc:
            logger.error(
                "%-*s  %s  %s", width, kernel, _verdict("ERROR", stream=sys.stderr), exc
            )
            status = 1
            continue

        outputs = sum(len(indices) for _, indices in result.output_indices)
        if result.race_verdict != "PASS" or result.spec_verdict != "EQUIVALENT":
            status = 1
        print(
            f"{kernel:<{width}}  {outputs:>7,}  {_verdict(result.race_verdict, 7)}  "
            f"{_verdict(result.spec_verdict)}"
        )
    return status


def verify_variants(operations):
    return print_results(
        f"{op}Float{bits}{'' if op == 'MatrixMultiplication' else 'Kernel'}"
        for op in operations
        for bits in (16, 8)
    )


if __name__ == "__main__":
    operations = sys.argv[1:] or (
        *ACTIVATIONS,
        "RMSNorm",
        "RoPE",
        "MatrixVectorMultiplication",
        "ReductionSum",
        "Convolution2D",
        "MatrixMultiplication",
        "FusedGEMMAddSiLU",
    )
    sys.exit(verify_variants(operations))
