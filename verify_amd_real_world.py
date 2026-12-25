import argparse
import json
import logging
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import revolta
from verify_amd import KERNELS, _verdict

logger = logging.getLogger(__name__)
CASES = (
    "BitDeltaNeurIPS2024BatchedMatmul",
    "BitDeltaNeurIPS2024Matmul",
    "FlashAttentionNeurIPS2022Forward",
    "FlashAttentionNeurIPS2022Forward_1",
    "FlashSinkhornFusedSchurMatvec",
    "ForgettingAttentionICLR2025Forward",
    "FracChunkReadoutForward",
    "FracChunkStateForward",
    "LigerSelectiveLogprobForward",
    "LionNeurIPS2023Optimizer",
    "Mamba2ChunkScanForward",
    "Mamba2ChunkStateForward",
    "SageAttentionICLR2025",
)


def verify(case, race_only, liger_target):
    name, _, variant = case.partition("_")
    folder = KERNELS / name
    stem = f"kernel_{variant}" if variant else "kernel"
    config = json.loads((folder / "kernel.launch.json").read_bytes())
    spec = config.pop("spec", None)
    dims = config.pop("dims", None)
    if name == "LigerSelectiveLogprobForward":
        targets = next(a for a in config["arrays"] if a["name"] == "targets")
        targets["contents"] = [liger_target] * targets["shape"][0]
        dims["TARGET"] = dims["N"] + 1 if liger_target == -100 else liger_target + 1
    with TemporaryDirectory() as directory:
        assembly = Path(directory) / "kernel.s"
        copyfile(folder / f"{stem}.amdgcn.isa", assembly)
        if race_only or spec is None:
            return revolta.verify_race(assembly, config=config)
        return revolta.verify_kernel(
            assembly, spec=str(folder / spec), config=config, dims=dims
        )


def print_results(cases, race_only, liger_target):
    width = max(map(len, cases))
    print("Revolta  |  AMD gfx950  |  real-world kernels  |  CTA 0")
    if "LigerSelectiveLogprobForward" in cases:
        print(f"Liger uses a concrete target of {liger_target}.")
    print(f"{'Kernel':<{width}}  {'Outputs':>7}  {'Races':<7}  Spec", flush=True)
    verified = 0
    for case in cases:
        try:
            result = verify(case, race_only, liger_target)
        except revolta.EquivalenceError as exc:
            logger.error("%-*s  %7s  %-7s  UNPROVED  %s", width, case, "-", "PASS", exc)
            continue
        except revolta.GraphCheckError as exc:
            logger.error("%-*s  %7s  FAIL     %s", width, case, "-", exc)
            continue
        except (revolta.RevoltaError, OSError, ValueError) as exc:
            logger.error("%-*s  %7s  ERROR    %s", width, case, "-", exc)
            continue

        outputs = sum(len(indices) for _, indices in result.output_indices)
        race = result.race_verdict
        spec = getattr(result, "spec_verdict", "SKIPPED" if race_only else "NO SPEC")
        print(
            f"{case:<{width}}  {outputs:>7,}  {_verdict(race, 7)}  {_verdict(spec)}",
            flush=True,
        )
        if race == "PASS" and (race_only or spec == "EQUIVALENT"):
            verified += 1
    mode = "race checks passed" if race_only else "fully verified"
    print(f"{verified}/{len(cases)} {mode}")
    return int(verified != len(cases))


def main():
    parser = argparse.ArgumentParser(
        description="Verify archived MI350X kernels on workgroup (0, 0, 0)."
    )
    parser.add_argument("kernels", nargs="*", help="exact names (default: all)")
    parser.add_argument("--list", action="store_true", help="list archived kernels")
    parser.add_argument(
        "--liger-target",
        type=int,
        default=0,
        help="concrete Liger target in [0, 31999] or -100 for ignore (default: 0)",
    )
    parser.add_argument(
        "--race-only", action="store_true", help="only check races and synchronization"
    )
    args = parser.parse_args()
    if args.liger_target != -100 and args.liger_target not in range(32000):
        parser.error("--liger-target must be in [0, 31999] or -100")
    unknown = set(args.kernels).difference(CASES)
    if unknown:
        parser.error(f"Unknown kernels: {', '.join(sorted(unknown))}. See --list.")
    cases = tuple(dict.fromkeys(args.kernels)) or CASES
    if args.list:
        print(*cases, sep="\n")
        return 0
    return print_results(cases, args.race_only, args.liger_target)


if __name__ == "__main__":
    raise SystemExit(main())
