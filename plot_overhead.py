"""Plot the wall-clock breakdown written by ``profile_overhead.py``.

    python -m plot_overhead output_traces/<run>/overhead_profile.json
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from profile_overhead import STAGE_GROUPS

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
OTHER = "#a3a29c"
GROUP_COLORS = {
    "Candidate evaluation": "#2a78d6",
    "LLM API": "#eb6834",
    "Setup (one-time)": "#1baf7a",
}
STAGE_NAMES = {
    "eval/benchmark": "Benchmark (PTX vs Triton timing)",
    "eval/compute_sanitizer": "Compute Sanitizer (4 tools)",
    "eval/ncu_profile": "Nsight Compute profile",
    "eval/correctness_jit_load": "Correctness check + PTX load",
    "eval/ptxas_compile": "ptxas compile",
    "eval/volta_formal": "Volta formal verification",
    "triton/baseline_autotune": "Triton baseline autotune",
    "setup/build_operator": "Build operator",
    "setup/skill_upload": "Skill upload",
}
MIN_SHARE = 0.005


def _stage_name(stage):
    if stage.startswith("llm/api:"):
        return "LLM: " + stage.split(":", 1)[1].replace("_", " ")
    return STAGE_NAMES.get(stage, stage)


def _stage_color(stage):
    return GROUP_COLORS.get(STAGE_GROUPS[stage.split("/")[0]], OTHER)


def _style_axis(axis):
    axis.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(colors=TEXT_SECONDARY, length=0, labelsize=9)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def plot_stage_totals(axis, profile):
    total = profile["total_wall_clock_s"]
    stages = [
        (name, stage["seconds"])
        for name, stage in profile["stages"].items()
        if stage["seconds"] >= MIN_SHARE * total
    ]
    other = total - sum(seconds for _, seconds in stages)
    rows = [(_stage_name(name), seconds, _stage_color(name)) for name, seconds in stages]
    rows.append(("Other stages (<0.5% each)", other, OTHER))
    labels, seconds, colors = zip(*reversed(rows), strict=True)
    bars = axis.barh(labels, seconds, color=colors, height=0.62)
    for bar, value in zip(bars, seconds, strict=True):
        axis.text(
            bar.get_width() + total * 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f} s  ({100 * value / total:.1f}%)",
            va="center",
            fontsize=8.5,
            color=TEXT_PRIMARY,
        )
    _style_axis(axis)
    axis.tick_params(axis="y", colors=TEXT_PRIMARY)
    axis.set_xlim(0, max(seconds) * 1.28)
    axis.set_xlabel("Wall-clock time (s)", color=TEXT_SECONDARY, fontsize=9)
    axis.set_title(
        f"Time per stage ({total:.0f} s total)",
        loc="left",
        color=TEXT_PRIMARY,
        fontsize=11,
    )


def plot_timeline(axis, profile):
    lanes = list(GROUP_COLORS)
    for event in profile["events"]:
        lane = STAGE_GROUPS[event["stage"].split("/")[0]]
        if lane not in GROUP_COLORS or event["exclusive_s"] < 0.05:
            continue
        axis.broken_barh(
            [(event["start_s"], event["inclusive_s"])],
            (lanes.index(lane) - 0.3, 0.6),
            facecolors=GROUP_COLORS[lane],
            edgecolor=SURFACE,
            linewidth=1,
        )
    _style_axis(axis)
    axis.set_yticks(range(len(lanes)), lanes, color=TEXT_PRIMARY)
    axis.invert_yaxis()
    axis.set_xlim(0, profile["total_wall_clock_s"])
    axis.set_xlabel("Elapsed time since run start (s)", color=TEXT_SECONDARY, fontsize=9)
    axis.set_title("Pipeline timeline", loc="left", color=TEXT_PRIMARY, fontsize=11)


def plot_profile(profile_path, output_path):
    profile = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    figure, (totals_axis, timeline_axis) = plt.subplots(
        2,
        1,
        figsize=(9, 7.5),
        gridspec_kw={"height_ratios": (3, 1.2)},
        facecolor=SURFACE,
    )
    plot_stage_totals(totals_axis, profile)
    plot_timeline(timeline_axis, profile)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=color) for color in GROUP_COLORS.values()
    ]
    figure.legend(
        handles,
        GROUP_COLORS,
        loc="upper right",
        ncols=3,
        frameon=False,
        fontsize=9,
        labelcolor=TEXT_PRIMARY,
    )
    figure.suptitle(
        f"{profile['kernel']} · {profile['model']} ({profile['reasoning_effort']})",
        x=0.01,
        ha="left",
        color=TEXT_SECONDARY,
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    for suffix in (".png", ".pdf"):
        figure.savefig(output_path.with_suffix(suffix), dpi=200, facecolor=SURFACE)
    print(f"Wrote {output_path.with_suffix('.png')} and .pdf")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("profile", type=Path, help="Path to overhead_profile.json.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output path without extension; defaults to the profile's directory.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    plot_profile(args.profile, args.output or args.profile.with_name("overhead_plot"))


if __name__ == "__main__":
    main()
