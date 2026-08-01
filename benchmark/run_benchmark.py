"""Run the SCA-agent benchmark.

For every dataset in benchmark/datasets/manifest.json, this runs one or more
configurations N times and logs each run to benchmark/results/runs.csv:

  - tool_only : deterministic baseline; calls the attack engine directly (no LLM).
  - base      : agent with no RAG and no action tools (reasoning only).
  - kb        : agent with RAG only.
  - tools     : agent with action tools only.
  - kb_tools  : agent with RAG + action tools (the full agent).
  - ml_tool   : deterministic ML baseline (extract features + SCA-ML-RF) for the ML delta.

Each row records the ground truth, the deterministic tool verdict (reference), the
agent verdict, correctness, verdict/tool consistency (hallucination proxy), latency
and token usage. Aggregate with benchmark/score.py.

Usage (run from the repo root so package imports resolve):
    python -m benchmark.run_benchmark --configs tool_only kb_tools --runs 20
    python -m benchmark.run_benchmark --datasets synth_aes --runs 50 --temperature 0.7
"""

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from benchmark.sca_common import RESULTS_DIR, load_manifest
from benchmark import verifier

AGENT_CONFIGS = {
    "base": {"use_rag": False, "use_tools": False},
    "kb": {"use_rag": True, "use_tools": False},
    "tools": {"use_rag": False, "use_tools": True},
    "kb_tools": {"use_rag": True, "use_tools": True},
}
ALL_CONFIGS = ["tool_only", *AGENT_CONFIGS.keys(), "ml_tool"]

CSV_FIELDS = [
    "timestamp", "dataset_id", "source", "config", "run_idx",
    "ground_truth", "tool_verdict", "agent_verdict", "correct",
    "consistent_with_tool", "latency_s", "input_tokens", "output_tokens",
    "total_tokens", "error", "final_text",
]


def build_prompt(dataset: dict) -> str:
    return (
        "You are evaluating a cryptographic implementation for side-channel leakage.\n"
        f"Algorithm: {dataset.get('algorithm', 'Unknown')}\n"
        f"Hardware: {dataset.get('hardware', 'Unknown')}\n"
        f"Trace file: {dataset['path']}\n\n"
        "Run the appropriate side-channel analysis on this trace file per ISO/IEC 17825 "
        "and finish with a single explicit verdict line stating whether the implementation "
        "is VULNERABLE or SECURE."
    )


def _extract_usage(messages: list) -> dict:
    totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for m in messages:
        usage = getattr(m, "usage_metadata", None)
        if isinstance(usage, dict):
            for k in totals:
                totals[k] += int(usage.get(k, 0) or 0)
    return totals


def tool_reference_verdict(dataset: dict) -> tuple[str, dict]:
    """Deterministic verdict from the recommended attack (used as the consistency reference)."""
    from tools.toolbox_tool import _run_attack_core

    attack = dataset.get("recommended_attack", "SCA-STAT-TVLA")
    res = _run_attack_core(
        attack_code=attack,
        trace_file=dataset["path"],
        algorithm=dataset.get("algorithm", "Unknown"),
        hardware=dataset.get("hardware", "Unknown"),
    )
    return verifier.metric_verdict(res), res


def run_ml_tool(dataset: dict) -> tuple[str, dict, str]:
    """Deterministic ML baseline: extract features then run SCA-ML-RF (retrain)."""
    from pathlib import Path as _P
    from config.settings import FEATURES
    from trace_analyzer.preprocessing.preprocessing import compute_features_from_h5
    from tools.toolbox_tool import _run_attack_core

    try:
        FEATURES.mkdir(parents=True, exist_ok=True)
        feat_path = _P(FEATURES) / f"{dataset['dataset_id']}.csv"
        compute_features_from_h5(str(feat_path), dataset["path"])
        res = _run_attack_core(
            attack_code="SCA-ML-RF",
            features_file=str(feat_path),
            algorithm=dataset.get("algorithm", "Unknown"),
            hardware=dataset.get("hardware", "Unknown"),
            settings={"retrain": True},
        )
        return verifier.metric_verdict(res), res, ""
    except Exception as e:
        return verifier.UNKNOWN, {}, str(e)


def run_agent_once(agent, dataset: dict) -> tuple[str, dict, float, str]:
    prompt = build_prompt(dataset)
    t0 = time.time()
    try:
        result = agent.invoke({"messages": [{"role": "user", "content": prompt}]})
        messages = result["messages"]
        final = messages[-1].content
        text = final if isinstance(final, str) else str(final)
        usage = _extract_usage(messages)
        error = ""
    except Exception as e:
        text, usage, error = "", {}, str(e)
    return text, usage, time.time() - t0, error


def _append_rows(rows: list[dict]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "runs.csv"
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _row(dataset, config, run_idx, gt, tool_v, agent_v, latency, usage, error, text) -> dict:
    correct = None if agent_v == verifier.UNKNOWN else (agent_v == gt)
    consistent = verifier.is_consistent(agent_v, tool_v)
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset_id": dataset["dataset_id"],
        "source": dataset.get("source", ""),
        "config": config,
        "run_idx": run_idx,
        "ground_truth": gt,
        "tool_verdict": tool_v,
        "agent_verdict": agent_v,
        "correct": "" if correct is None else int(correct),
        "consistent_with_tool": "" if consistent is None else int(consistent),
        "latency_s": round(latency, 3),
        "input_tokens": (usage or {}).get("input_tokens", 0),
        "output_tokens": (usage or {}).get("output_tokens", 0),
        "total_tokens": (usage or {}).get("total_tokens", 0),
        "error": error,
        "final_text": (text or "").replace("\n", " ")[:500],
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", nargs="+", default=["tool_only", "kb_tools"],
                   choices=ALL_CONFIGS, help="Configurations to run")
    p.add_argument("--runs", type=int, default=20, help="Agent runs per dataset/config (default 20)")
    p.add_argument("--datasets", default="", help="Substring filter on dataset_id")
    p.add_argument("--temperature", type=float, default=0.7, help="LLM temperature for agent configs")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_manifest()
    if args.datasets:
        manifest = [d for d in manifest if args.datasets.lower() in d["dataset_id"].lower()]
    if not manifest:
        raise SystemExit("No datasets in manifest. Run generate_synthetic / convert_* first.")

    # Lazily build one agent per requested agent-config (reused across runs).
    agents: dict[str, Any] = {}
    need_agent = [c for c in args.configs if c in AGENT_CONFIGS]
    if need_agent:
        from agent.agent import build_agent
        for cfg in need_agent:
            agents[cfg] = build_agent(temperature=args.temperature, **AGENT_CONFIGS[cfg])

    for dataset in manifest:
        gt = verifier.ground_truth_verdict(bool(dataset["ground_truth"]["vulnerable"]))
        tool_v, _tool_res = tool_reference_verdict(dataset)
        print(f"\n=== {dataset['dataset_id']}  (ground_truth={gt}, tool={tool_v}) ===")

        rows: list[dict] = []
        for config in args.configs:
            if config == "tool_only":
                rows.append(_row(dataset, config, 0, gt, tool_v, tool_v, 0.0, {}, "", f"tool={tool_v}"))
                print(f"  tool_only: verdict={tool_v} correct={int(tool_v == gt)}")
            elif config == "ml_tool":
                ml_v, _res, err = run_ml_tool(dataset)
                rows.append(_row(dataset, config, 0, gt, tool_v, ml_v, 0.0, {}, err, f"ml={ml_v}"))
                print(f"  ml_tool: verdict={ml_v} correct={'' if ml_v==verifier.UNKNOWN else int(ml_v==gt)}")
            else:
                for i in range(args.runs):
                    text, usage, latency, error = run_agent_once(agents[config], dataset)
                    agent_v = verifier.parse_verdict(text)
                    rows.append(_row(dataset, config, i, gt, tool_v, agent_v, latency, usage, error, text))
                correct = sum(1 for r in rows if r["config"] == config and r["correct"] == 1)
                print(f"  {config}: {correct}/{args.runs} correct")
        _append_rows(rows)

    print(f"\nDone. Runs appended to {RESULTS_DIR / 'runs.csv'}")


if __name__ == "__main__":
    main()
