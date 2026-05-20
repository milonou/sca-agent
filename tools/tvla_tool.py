"""
LangChain tool: run TVLA (Test Vector Leakage Assessment) on a numpy trace file.
Adapted from SCA-GPT/tvla_tool.py.
"""
import json
from pathlib import Path

import numpy as np
from langchain.tools import tool

from config.settings import ATTACKS_DIR, REPORTS


def _compute_tvla(npy_file: str) -> dict:
    data = np.load(npy_file)
    if data.ndim != 2:
        raise ValueError(f"Expected 2-D array (num_points, num_traces), got shape {data.shape}")

    num_points, num_traces = data.shape
    half = num_traces // 2
    g1, g2 = data[:, :half], data[:, half:]

    mean1, mean2 = np.mean(g1, axis=1), np.mean(g2, axis=1)
    var1,  var2  = np.var(g1,  axis=1, ddof=1), np.var(g2, axis=1, ddof=1)
    denom = np.sqrt(var1 / half + var2 / half) + 1e-30
    t_values = np.abs((mean1 - mean2) / denom)

    max_t = float(np.max(t_values))
    leak_points = int(np.sum(t_values > 4.5))
    return {
        "num_traces": num_traces,
        "num_points": num_points,
        "max_t_statistic": round(max_t, 4),
        "leaking_sample_points": leak_points,
        "threshold": 4.5,
        "verdict": "VULNERABLE" if max_t > 4.5 else "PASS",
    }


@tool
def run_tvla(trace_file: str) -> str:
    """
    Run TVLA (Welch t-test leakage assessment) on a numpy trace file (.npy).
    The trace array must be 2-D with shape (num_sample_points, num_traces),
    where the first half of traces are fixed-plaintext and the second half are
    random-plaintext (standard TVLA split).

    Input: absolute or relative path to the .npy trace file.
    Output: JSON with verdict (VULNERABLE / PASS), max |t| statistic, number
            of leaking sample points, and basic trace metadata.
    """
    try:
        result = _compute_tvla(trace_file)
        return json.dumps(result, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})
