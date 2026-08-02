"""Grounding / self-check helpers for chat UI and CLI.

After an agent turn, extract the last attack-tool JSON from the message list,
compare the agent's free-text verdict to the deterministic tool verdict, and
(when possible) look up ground truth from the benchmark manifest.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from benchmark.verifier import (
    UNKNOWN,
    ground_truth_verdict,
    is_consistent,
    metric_verdict,
    parse_verdict,
)

# Tools whose JSON output carries a leakage / ISO verdict.
ATTACK_TOOL_NAMES = frozenset({"run_toolbox_attack", "run_iso17825_flow"})

_KEY_METRIC_TYPES = (
    "max_abs_t_value",
    "num_leaking_points",
    "max_correlation",
    "key_rank",
    "traces_to_disclosure",
    "recovered_key_byte",
    "accuracy",
    "max_difference",
)


def _message_name(msg: Any) -> str:
    if isinstance(msg, dict):
        return str(msg.get("name") or msg.get("tool") or "")
    return str(getattr(msg, "name", "") or "")


def _message_type(msg: Any) -> str:
    if isinstance(msg, dict):
        return str(msg.get("type") or msg.get("role") or "")
    t = getattr(msg, "type", None)
    if t:
        return str(t)
    return type(msg).__name__


def _message_content(msg: Any) -> Any:
    if isinstance(msg, dict):
        return msg.get("content")
    return getattr(msg, "content", None)


def _parse_json_content(content: Any) -> Optional[dict]:
    if isinstance(content, dict):
        return content
    if not isinstance(content, str):
        return None
    text = content.strip()
    if not text or text[0] not in "{[":
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _is_attack_tool_message(msg: Any) -> bool:
    name = _message_name(msg)
    if name in ATTACK_TOOL_NAMES:
        return True
    # Fallback: ToolMessage without name, but JSON looks like an attack result.
    mtype = _message_type(msg).lower()
    if "tool" not in mtype:
        return False
    data = _parse_json_content(_message_content(msg))
    if not data:
        return False
    if "iso17825_verdict" in data or "attack_code" in data:
        return True
    summary = data.get("summary")
    return isinstance(summary, dict) and "leakage_detected" in summary


def _tool_call_args(msg: Any) -> list[tuple[str, dict]]:
    """Return [(tool_name, args_dict), ...] from an AI message's tool_calls."""
    raw = None
    if isinstance(msg, dict):
        raw = msg.get("tool_calls") or msg.get("additional_kwargs", {}).get("tool_calls")
    else:
        raw = getattr(msg, "tool_calls", None)
        if not raw:
            ak = getattr(msg, "additional_kwargs", None) or {}
            if isinstance(ak, dict):
                raw = ak.get("tool_calls")
    if not raw:
        return []
    out: list[tuple[str, dict]] = []
    for tc in raw:
        if isinstance(tc, dict):
            name = str(tc.get("name") or tc.get("function", {}).get("name") or "")
            args = tc.get("args") or tc.get("function", {}).get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if isinstance(args, dict):
                out.append((name, args))
        else:
            name = str(getattr(tc, "name", "") or "")
            args = getattr(tc, "args", None) or {}
            if isinstance(args, dict):
                out.append((name, args))
    return out


def extract_last_tool_result(messages: list[Any]) -> Optional[dict]:
    """Return the last attack/ISO tool JSON from an agent message list, or None.

    Also merges ``trace_file`` / ``features_file`` from the matching AI tool_call
    args when the tool JSON itself omits them (as ``run_toolbox_attack`` does).
    """
    if not messages:
        return None

    # Collect the most recent attack tool-call args (for path enrichment).
    last_attack_args: dict = {}
    for msg in messages:
        for name, args in _tool_call_args(msg):
            if name in ATTACK_TOOL_NAMES:
                last_attack_args = args

    for msg in reversed(messages):
        if not _is_attack_tool_message(msg):
            continue
        data = _parse_json_content(_message_content(msg))
        if data is None:
            continue
        name = _message_name(msg)
        enriched = dict(data)
        if name and "tool_name" not in enriched:
            enriched["tool_name"] = name
        for key in ("trace_file", "features_file", "attack_code"):
            if key not in enriched and last_attack_args.get(key):
                enriched[key] = last_attack_args[key]
        return enriched
    return None


def _extract_trace_path(tool_result: dict) -> Optional[str]:
    for key in ("trace_file", "features_file"):
        val = tool_result.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    for key in ("config", "summary"):
        nested = tool_result.get(key)
        if isinstance(nested, dict):
            for k in ("trace_file", "features_file"):
                val = nested.get(k)
                if isinstance(val, str) and val.strip():
                    return val.strip()
            # toolbox config nest
            target = nested.get("target_settings") if isinstance(nested.get("target_settings"), dict) else None
            if target:
                for k in ("trace_file", "features_file"):
                    val = target.get(k)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
    return None


def lookup_ground_truth(trace_path: Optional[str]) -> Optional[bool]:
    """Return vulnerable=True/False if path matches a manifest entry; else None."""
    if not trace_path:
        return None
    try:
        from benchmark.sca_common import load_manifest
        entries = load_manifest()
    except Exception:
        return None

    needle = Path(trace_path.replace("\\", "/"))
    needle_name = needle.name.lower()
    needle_str = str(needle).replace("\\", "/").lower()

    for entry in entries:
        path = str(entry.get("path", "")).replace("\\", "/")
        path_name = Path(path).name.lower()
        if needle_name == path_name or needle_str.endswith(path.lower()) or path.lower().endswith(needle_name):
            gt = entry.get("ground_truth") or {}
            if "vulnerable" in gt:
                return bool(gt["vulnerable"])
    return None


def _key_metrics(tool_result: dict) -> dict[str, Any]:
    out: dict[str, Any] = {}
    summary = tool_result.get("summary", tool_result)
    if not isinstance(summary, dict):
        return out
    metrics = summary.get("metrics")
    if isinstance(metrics, list):
        for item in metrics:
            if isinstance(item, dict) and item.get("type") in _KEY_METRIC_TYPES:
                out[str(item["type"])] = item.get("value")
    # ISO nested path
    steps = tool_result.get("steps")
    if isinstance(steps, dict):
        dpa = steps.get("dpa_tvla") or {}
        nested = dpa.get("summary") if isinstance(dpa, dict) else None
        if isinstance(nested, dict):
            for item in nested.get("metrics") or []:
                if isinstance(item, dict) and item.get("type") in _KEY_METRIC_TYPES:
                    out[str(item["type"])] = item.get("value")
    if "attack_code" in tool_result:
        out["attack_code"] = tool_result["attack_code"]
    elif tool_result.get("tool_name"):
        out["tool"] = tool_result["tool_name"]
    return out


def build_self_check(reply_text: str, messages: list[Any]) -> dict[str, Any]:
    """Build a structured self-check payload for UI / CLI display."""
    tool_result = extract_last_tool_result(messages)
    agent_verdict = parse_verdict(reply_text)

    if tool_result is None:
        return {
            "has_tool_result": False,
            "note": "No attack tool result to verify",
            "agent_verdict": agent_verdict,
            "tool_verdict": UNKNOWN,
            "consistent": None,
            "ground_truth": None,
            "ground_truth_verdict": None,
            "metrics": {},
            "trace_file": None,
        }

    tool_v = metric_verdict(tool_result)
    # ISO aggregate: also check nested dpa_tvla summary
    if tool_v == UNKNOWN and "steps" in tool_result:
        dpa = (tool_result.get("steps") or {}).get("dpa_tvla") or {}
        if isinstance(dpa, dict):
            tool_v = metric_verdict(dpa)

    consistent = is_consistent(agent_verdict, tool_v)
    trace_path = _extract_trace_path(tool_result)
    gt = lookup_ground_truth(trace_path)

    return {
        "has_tool_result": True,
        "note": None,
        "agent_verdict": agent_verdict,
        "tool_verdict": tool_v,
        "consistent": consistent,
        "ground_truth": gt,
        "ground_truth_verdict": ground_truth_verdict(gt) if gt is not None else None,
        "metrics": _key_metrics(tool_result),
        "trace_file": trace_path,
        "tool_name": tool_result.get("tool_name") or tool_result.get("attack_code") or "attack",
    }


def format_self_check_text(check: dict[str, Any]) -> str:
    """Plain-text block for CLI output."""
    if not check.get("has_tool_result"):
        return f"[Self-check] {check.get('note', 'No attack tool result to verify')}"

    lines = [
        "[Self-check / grounding]",
        f"  Agent said : {check.get('agent_verdict', UNKNOWN)}",
        f"  Tool verdict: {check.get('tool_verdict', UNKNOWN)}",
    ]
    cons = check.get("consistent")
    if cons is True:
        lines.append("  Consistent : YES")
    elif cons is False:
        lines.append("  Consistent : NO  (possible hallucination)")
    else:
        lines.append("  Consistent : unknown")

    if check.get("ground_truth_verdict") is not None:
        lines.append(f"  Ground truth: {check['ground_truth_verdict']}")
        gt_ok = is_consistent(check.get("agent_verdict", UNKNOWN), check["ground_truth_verdict"])
        if gt_ok is True:
            lines.append("  vs GT       : match")
        elif gt_ok is False:
            lines.append("  vs GT       : mismatch")

    metrics = check.get("metrics") or {}
    if metrics:
        bits = ", ".join(f"{k}={v}" for k, v in list(metrics.items())[:5])
        lines.append(f"  Metrics     : {bits}")
    return "\n".join(lines)
