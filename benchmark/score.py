"""Aggregate benchmark/results/runs.csv into the paper's metric tables (+ optional plots).

Produces, per configuration:
  - accuracy (verdict == ground truth) and unknown-verdict rate
  - FPR / FNR (positive class = "vulnerable")
  - hallucination rate (agent verdict disagrees with the deterministic tool)  [Delta 1]
  - mean latency and mean token usage                                          [Delta 2 efficiency]
And a per-dataset accuracy matrix plus an ML-vs-statistical comparison           [Delta 3].

Outputs: prints Markdown tables, writes benchmark/results/summary.md and summary.json,
and (if matplotlib is available) accuracy/hallucination bar charts as PNGs.

Usage:
    python -m benchmark.score
    python -m benchmark.score --runs-csv benchmark/results/runs.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from benchmark.sca_common import RESULTS_DIR


def _to_float(x: str, default: float = 0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def load_rows(csv_path: Path) -> list[dict]:
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _fraction(num: int, den: int) -> float:
    return (num / den) if den else 0.0


def config_metrics(rows: list[dict]) -> dict[str, dict[str, Any]]:
    by_config: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_config[r["config"]].append(r)

    out: dict[str, dict[str, Any]] = {}
    for config, rs in sorted(by_config.items()):
        n = len(rs)
        n_unknown = sum(1 for r in rs if r["agent_verdict"] == "unknown")
        n_correct = sum(1 for r in rs if r["correct"] == "1")

        gt_secure = [r for r in rs if r["ground_truth"] == "secure"]
        gt_vuln = [r for r in rs if r["ground_truth"] == "vulnerable"]
        fp = sum(1 for r in gt_secure if r["agent_verdict"] == "vulnerable")
        fn = sum(1 for r in gt_vuln if r["agent_verdict"] == "secure")

        defined = [r for r in rs if r["consistent_with_tool"] in ("0", "1")]
        inconsistent = sum(1 for r in defined if r["consistent_with_tool"] == "0")

        out[config] = {
            "n": n,
            "accuracy": _fraction(n_correct, n),
            "unknown_rate": _fraction(n_unknown, n),
            "fpr": _fraction(fp, len(gt_secure)),
            "fnr": _fraction(fn, len(gt_vuln)),
            "hallucination_rate": _fraction(inconsistent, len(defined)),
            "mean_latency_s": mean([_to_float(r["latency_s"]) for r in rs]) if rs else 0.0,
            "mean_total_tokens": mean([_to_float(r["total_tokens"]) for r in rs]) if rs else 0.0,
        }
    return out


def per_dataset_accuracy(rows: list[dict]) -> dict[str, dict[str, float]]:
    acc: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        val = 1 if r["correct"] == "1" else 0
        acc[r["dataset_id"]][r["config"]].append(val)
    return {ds: {cfg: mean(v) for cfg, v in cfgs.items()} for ds, cfgs in acc.items()}


def _fmt_pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def render_config_table(metrics: dict[str, dict[str, Any]]) -> str:
    header = "| Config | N | Accuracy | Unknown | FPR | FNR | Hallucination | Mean latency (s) | Mean tokens |"
    sep = "|---|---|---|---|---|---|---|---|---|"
    lines = [header, sep]
    for cfg, m in metrics.items():
        lines.append(
            f"| {cfg} | {m['n']} | {_fmt_pct(m['accuracy'])} | {_fmt_pct(m['unknown_rate'])} | "
            f"{_fmt_pct(m['fpr'])} | {_fmt_pct(m['fnr'])} | {_fmt_pct(m['hallucination_rate'])} | "
            f"{m['mean_latency_s']:.2f} | {m['mean_total_tokens']:.0f} |"
        )
    return "\n".join(lines)


def render_dataset_table(ds_acc: dict[str, dict[str, float]]) -> str:
    configs = sorted({cfg for cfgs in ds_acc.values() for cfg in cfgs})
    header = "| Dataset | " + " | ".join(configs) + " |"
    sep = "|---|" + "|".join(["---"] * len(configs)) + "|"
    lines = [header, sep]
    for ds in sorted(ds_acc):
        cells = [_fmt_pct(ds_acc[ds].get(cfg, 0.0)) if cfg in ds_acc[ds] else "-" for cfg in configs]
        lines.append(f"| {ds} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_ml_comparison(metrics: dict[str, dict[str, Any]]) -> str:
    rows = []
    for cfg in ("tool_only", "ml_tool"):
        if cfg in metrics:
            rows.append(f"| {cfg} | {_fmt_pct(metrics[cfg]['accuracy'])} | {_fmt_pct(metrics[cfg]['fpr'])} | {_fmt_pct(metrics[cfg]['fnr'])} |")
    if not rows:
        return "_No tool_only/ml_tool runs found._"
    return "\n".join(["| Detector | Accuracy | FPR | FNR |", "|---|---|---|---|", *rows])


def maybe_plot(metrics: dict[str, dict[str, Any]], out_dir: Path) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []

    saved = []
    configs = list(metrics.keys())

    for metric_key, title, fname in [
        ("accuracy", "Verdict accuracy by configuration", "accuracy.png"),
        ("hallucination_rate", "Hallucination rate by configuration", "hallucination.png"),
    ]:
        values = [metrics[c][metric_key] for c in configs]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(configs, values, color="#3b6ea5")
        ax.set_ylim(0, 1)
        ax.set_ylabel(metric_key)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        path = out_dir / fname
        fig.savefig(path, dpi=120)
        plt.close(fig)
        saved.append(str(path))
    return saved


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-csv", type=Path, default=RESULTS_DIR / "runs.csv")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.runs_csv.exists():
        raise SystemExit(f"No results file at {args.runs_csv}. Run run_benchmark.py first.")

    rows = load_rows(args.runs_csv)
    if not rows:
        raise SystemExit("runs.csv is empty.")

    metrics = config_metrics(rows)
    ds_acc = per_dataset_accuracy(rows)

    config_table = render_config_table(metrics)
    dataset_table = render_dataset_table(ds_acc)
    ml_table = render_ml_comparison(metrics)

    report = (
        "# SCA-agent benchmark results\n\n"
        "## Per-configuration metrics\n\n" + config_table + "\n\n"
        "## Per-dataset accuracy\n\n" + dataset_table + "\n\n"
        "## ML vs statistical detector (deterministic baselines)\n\n" + ml_table + "\n"
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "summary.md").write_text(report, encoding="utf-8")
    (RESULTS_DIR / "summary.json").write_text(
        json.dumps({"config_metrics": metrics, "per_dataset_accuracy": ds_acc}, indent=2),
        encoding="utf-8",
    )
    plots = maybe_plot(metrics, RESULTS_DIR)

    print(report)
    if plots:
        print("Saved plots:\n" + "\n".join(plots))
    else:
        print("(matplotlib not available; skipped plots)")
    print(f"Wrote {RESULTS_DIR / 'summary.md'} and {RESULTS_DIR / 'summary.json'}")


if __name__ == "__main__":
    main()
