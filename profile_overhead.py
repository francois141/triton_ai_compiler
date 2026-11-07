"""Wall-clock breakdown of an agent run and of conventional Triton compilation.

Wraps the agent's stages with exclusive timers (nested work is charged to the
innermost stage, so an evaluation inside an LLM tool call counts as evaluation
time, not LLM time) without modifying ``agent.py`` or ``ptx_gym``.

    python -m profile_overhead triton SigmoidFloat16Kernel
    python -m profile_overhead agent SigmoidFloat16Kernel --model gpt-6-astra \
        --reasoning-effort medium
"""

import argparse
import functools
import json
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

STAGE_GROUPS = {
    "setup": "Setup (one-time)",
    "triton": "Setup (one-time)",
    "llm": "LLM API",
    "tool": "Tool execution (non-GPU)",
    "eval": "Candidate evaluation",
    "agent": "Agent bookkeeping",
}


class StageTimer:
    def __init__(self):
        self.stack = []
        self.exclusive = defaultdict(float)
        self.counts = defaultdict(int)
        self.events = []
        self.origin = perf_counter()

    def in_stage(self, prefix):
        return any(frame[0].startswith(prefix) for frame in self.stack)

    def wrap(self, label, fn, on_result=None):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            name = label(*args, **kwargs) if callable(label) else label
            frame = [name, perf_counter(), 0.0]
            self.stack.append(frame)
            try:
                result = fn(*args, **kwargs)
            finally:
                self.stack.pop()
                elapsed = perf_counter() - frame[1]
                self.exclusive[name] += elapsed - frame[2]
                self.counts[name] += 1
                if self.stack:
                    self.stack[-1][2] += elapsed
                event = {
                    "stage": name,
                    "start_s": round(frame[1] - self.origin, 3),
                    "inclusive_s": round(elapsed, 3),
                    "exclusive_s": round(elapsed - frame[2], 3),
                }
                self.events.append(event)
            if on_result is not None:
                event.update(on_result(result, *args, **kwargs))
            return result

        return wrapper

    def patch(self, owner, attribute, label, on_result=None):
        setattr(
            owner, attribute, self.wrap(label, getattr(owner, attribute), on_result)
        )

    def summary(self, total_s):
        stages = dict(self.exclusive)
        stages["agent/other (traces, prompts, logging)"] = total_s - sum(
            stages.values()
        )
        groups = defaultdict(float)
        for name, seconds in stages.items():
            groups[STAGE_GROUPS[name.split("/")[0]]] += seconds
        return {
            "total_wall_clock_s": total_s,
            "groups_s": dict(sorted(groups.items(), key=lambda item: -item[1])),
            "stages": {
                name: {"seconds": seconds, "calls": self.counts.get(name, 1)}
                for name, seconds in sorted(stages.items(), key=lambda item: -item[1])
            },
        }


def print_summary(summary):
    total = summary["total_wall_clock_s"]
    print(f"\n=== Wall-clock breakdown ({total:.1f}s total) ===")
    for name, seconds in summary["groups_s"].items():
        print(f"{name:<44}{seconds:>10.1f}s {100 * seconds / total:>6.1f}%")
    print("--- per stage ---")
    for name, stage in summary["stages"].items():
        print(
            f"{name:<44}{stage['seconds']:>10.1f}s {stage['calls']:>5} calls "
            f"{100 * stage['seconds'] / total:>6.1f}%"
        )


def _sync_time(fn):
    import torch

    torch.cuda.synchronize()
    start = perf_counter()
    fn()
    torch.cuda.synchronize()
    return perf_counter() - start


def profile_triton(kernel_name):
    import torch
    from ptx_gym.helpers.triton import clear_triton_cache

    from ptx_gym import resolve_kernel

    operator_cls = resolve_kernel(kernel_name)
    torch.ones(1, device="cuda").sum().item()

    clear_triton_cache()
    operator = operator_cls(ptx={"tuning_config": {}})
    inputs = operator.get_random_input()
    cold_first_launch = _sync_time(lambda: operator.forward_triton(inputs))
    warm_launch = _sync_time(lambda: operator.forward_triton(inputs))

    disk_cached = operator_cls(ptx={"tuning_config": {}})
    disk_cache_first_launch = _sync_time(lambda: disk_cached.forward_triton(inputs))

    clear_triton_cache()
    start = perf_counter()
    tuned = operator_cls()
    autotune_s = perf_counter() - start

    result = {
        "kernel": kernel_name,
        "cold_jit_compile_one_config_s": cold_first_launch - warm_launch,
        "disk_cache_hit_first_launch_s": disk_cache_first_launch,
        "warm_launch_s": warm_launch,
        "cold_autotune_s": autotune_s,
        "autotune_configs": tuned.tuning_result.evaluated_configurations,
        "selected_config": tuned.best_config,
    }
    print(json.dumps(result, indent=2))
    return result


def _usage(response, *_args, **_kwargs):
    usage = getattr(response, "usage", None)
    details = getattr(usage, "output_tokens_details", None)
    cached = getattr(getattr(usage, "input_tokens_details", None), "cached_tokens", 0)
    return {
        "input_tokens": getattr(usage, "input_tokens", None),
        "cached_input_tokens": cached,
        "output_tokens": getattr(usage, "output_tokens", None),
        "reasoning_tokens": getattr(details, "reasoning_tokens", None),
    }


def _evaluation_outcome(timer):
    def outcome(evaluation, *_args, **_kwargs):
        return {
            "source": "tool_call" if timer.in_stage("tool/") else "agent_loop",
            "compiles": evaluation.compiles,
            "correct": evaluation.correct,
            "passed": evaluation.passed,
            "speedup_vs_triton": evaluation.speedup_vs_triton,
            "message": (evaluation.message or "")[:200],
        }

    return outcome


def install_agent_timers(timer, trace_holder):
    from openai.resources.responses import Responses
    from ptx_gym.evaluation import evaluate as evaluate_module
    from ptx_gym.evaluation.verification import OutputVerifier
    from ptx_gym.kernels.base import TritonPTXKernel

    import agent
    from utils import providers, response

    pipeline = {"name": "unknown"}

    def request_label(*_args, **kwargs):
        pipeline["name"] = kwargs.get("pipeline") or "unnamed"
        return f"llm/client_side:{pipeline['name']}"

    def trace_directory(path, *_args, **_kwargs):
        trace_holder.append(path)
        return {}

    timer.patch(TritonPTXKernel, "autotune", "triton/baseline_autotune")
    timer.patch(agent, "verifier_for_kernel", "setup/build_operator")
    timer.patch(agent, "dump_kernel_ptx", "setup/dump_triton_ptx")
    timer.patch(agent, "create_provider_session", "setup/skill_upload")
    timer.patch(agent, "build_prompt_sections", "setup/prompt_sections")
    timer.patch(
        agent, "create_trace_directory", "setup/trace_directory", trace_directory
    )
    timer.patch(providers, "request_openai_json", request_label)
    timer.patch(
        Responses, "create", lambda *_a, **_k: f"llm/api:{pipeline['name']}", _usage
    )
    timer.patch(
        response,
        "_run_ptx_tool",
        lambda tool_name, *_args, **_kwargs: f"tool/{tool_name}",
    )
    timer.patch(
        evaluate_module.TritonPTXCandidateEvaluator,
        "evaluate",
        "eval/other",
        _evaluation_outcome(timer),
    )
    timer.patch(evaluate_module, "clear_triton_cache", "eval/clear_triton_cache")
    timer.patch(evaluate_module, "compile_ptx", "eval/ptxas_compile")
    timer.patch(evaluate_module, "diagnose_ptx", "eval/compute_sanitizer")
    timer.patch(evaluate_module, "verify_ptx_with_volta", "eval/volta_formal")
    timer.patch(OutputVerifier, "verify", "eval/correctness_jit_load")
    timer.patch(evaluate_module, "benchmark_operator", "eval/benchmark")
    timer.patch(evaluate_module, "profile_ptx_with_ncu", "eval/ncu_profile")


def profile_agent(args):
    from ptx_gym.helpers.triton import clear_triton_cache

    import agent

    timer = StageTimer()
    trace_holder = []
    install_agent_timers(timer, trace_holder)
    clear_triton_cache()
    start = perf_counter()
    error = None
    try:
        agent.run_agent_loop(
            args.kernel,
            model=args.model,
            provider="openai",
            max_tool_rounds=args.max_tool_rounds,
            max_repair_attempts=args.max_repair_attempts,
            max_budget_usd=args.max_budget,
            reasoning_effort=args.reasoning_effort,
            trace_path=args.trace_path,
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        summary = timer.summary(perf_counter() - start)
        summary.update(
            {
                "kernel": args.kernel,
                "model": args.model,
                "reasoning_effort": args.reasoning_effort,
                "error": error,
                "events": timer.events,
            }
        )
        output = (
            Path(trace_holder[0]) if trace_holder else args.trace_path
        ) / "overhead_profile.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, indent=2, default=str) + "\n")
        print_summary(summary)
        print(f"=== Wrote {output} ===")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("triton", "agent"))
    parser.add_argument("kernel")
    parser.add_argument("--model", default="gpt-6-astra")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--max-tool-rounds", type=int, default=3)
    parser.add_argument("--max-repair-attempts", type=int, default=2)
    parser.add_argument("--max-budget", type=float)
    parser.add_argument("--trace-path", type=Path, default=Path("output_traces"))
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "triton":
        profile_triton(args.kernel)
    else:
        profile_agent(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
