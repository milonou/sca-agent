"""
LangChain tool: run the ISO/IEC 17825 gated test flow (Timing Analysis -> Simple Power
Analysis -> Differential Power Analysis) as documented in the project's own SCA knowledge
base (rag_data/long_term_memory_cpa.json).

Scope note: Timing Analysis and full asymmetric-cipher SPA (36-segment waveform
classification) are not implemented -- both require capabilities (timing-crossing
detection, PCA/clustering-based bit classification with visual verification) that don't
exist anywhere in trace_analyzer. This flow stubs TA as "not evaluated", auto-skips SPA
for symmetric ciphers per the standard's own rule, and reports SPA as "not evaluated" for
asymmetric ciphers rather than running the unrelated SCA-POWER-SPA technique and presenting
it as an ISO SPA verdict. DPA is run as TVLA (trace_analyzer/attacks/stat_attacks.py),
which is what the standard's own DPA step actually is.
"""
import json
import re
from datetime import datetime

from langchain.tools import tool

from config.settings import REPORTS
from tools.toolbox_tool import _run_attack_core

# Post-quantum schemes (Kyber, Dilithium, NTRU, ...) are deliberately excluded: the
# documented SPA methodology is written for classical RSA/ECC scalar-mult/exponentiation
# and doesn't obviously generalize, so those fall through to "unknown" instead.
SYMMETRIC_ALGORITHMS = {
    "AES", "AES-128", "AES-192", "AES-256", "DES", "3DES", "TDES", "TRIPLE DES",
    "SM4", "CHACHA20", "SALSA20", "CAMELLIA", "PRESENT", "SERPENT", "TWOFISH",
    "BLOWFISH", "RC4", "RC5", "RC6", "ARIA", "SEED", "HIGHT", "CLEFIA", "GIFT",
    "SPECK", "SIMON", "IDEA", "SKIPJACK", "KASUMI", "MISTY1",
}
ASYMMETRIC_ALGORITHMS = {
    "RSA", "ECC", "ECDSA", "ECDH", "ECDHE", "EDDSA", "ED25519", "ED448",
    "X25519", "X448", "DSA", "DH", "DIFFIE-HELLMAN", "ELGAMAL", "ECIES", "SM2",
}


def _classify_algorithm(algorithm: str) -> str:
    normalized = (algorithm or "").strip().upper()
    for kw in SYMMETRIC_ALGORITHMS:
        if re.search(rf"\b{re.escape(kw)}\b", normalized):
            return "symmetric"
    for kw in ASYMMETRIC_ALGORITHMS:
        if re.search(rf"\b{re.escape(kw)}\b", normalized):
            return "asymmetric"
    return "unknown"


@tool
def run_iso17825_flow(trace_file: str, algorithm: str = "Unknown", hardware: str = "Unknown") -> str:
    """
    Run the ISO/IEC 17825 gated test flow: Timing Analysis, Simple Power Analysis,
    Differential Power Analysis (= TVLA). Use this for a full compliance-style request
    ("run the ISO 17825 flow / full compliance check"), not for a single named technique
    (use run_toolbox_attack directly for TVLA/SPA/DPA/CPA/ML individually).

    This is a PARTIAL assessment, not a certification: Timing Analysis is not automated,
    and for asymmetric algorithms the full SPA classification is not automated either.

    Args:
      trace_file: path to a registered .h5 trace file
      algorithm: cryptographic algorithm name, e.g. "AES", "RSA", "ECC"
      hardware: hardware platform, e.g. "STM32F103", "Smart Card 7816"

    Output: JSON with per-step results and an overall iso17825_verdict.
    """
    try:
        ta_step = {
            "status": "not_evaluated",
            "note": "Timing analysis requires separate methodology/equipment; not automated by this tool.",
        }

        classification = _classify_algorithm(algorithm)
        if classification == "symmetric":
            spa_step = {
                "status": "skipped",
                "classification": classification,
                "reason": "symmetric cipher — no observable key-expansion bit pattern per ISO/IEC 17825",
            }
        elif classification == "asymmetric":
            spa_step = {
                "status": "not_evaluated",
                "classification": classification,
                "reason": "full 36-segment SPA classification not implemented; requires manual analysis",
            }
        else:
            spa_step = {
                "status": "unknown",
                "classification": classification,
                "reason": "cannot auto-classify algorithm as symmetric/asymmetric",
            }

        tvla_result = _run_attack_core(
            "SCA-STAT-TVLA", trace_file=trace_file, algorithm=algorithm, hardware=hardware,
        )
        if "error" in tvla_result or tvla_result.get("status") not in ("success",):
            dpa_step = {"status": "error", "attack_code": "SCA-STAT-TVLA", **tvla_result}
            verdict = "incomplete_error"
        else:
            summary = tvla_result.get("summary", {})
            dpa_step = {
                "status": "success",
                "attack_code": "SCA-STAT-TVLA",
                "config_file": tvla_result.get("config_file"),
                "report_file": tvla_result.get("report_file"),
                "leakage_detected": summary.get("leakage_detected"),
                "severity_level": summary.get("severity_level"),
                "summary": summary,
            }
            verdict = "leakage_detected" if summary.get("leakage_detected") else "no_leakage_detected"

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = REPORTS / f"report_ISO17825_{timestamp}.json"
        REPORTS.mkdir(parents=True, exist_ok=True)

        aggregate = {
            "status": "success",
            "flow": "ISO17825",
            "algorithm": algorithm,
            "hardware": hardware,
            "trace_file": trace_file,
            "iso17825_verdict": verdict,
            "overall_note": (
                "PARTIAL assessment: Timing Analysis is not automated by this tool; for asymmetric "
                "algorithms full SPA classification is not automated either. This is not an "
                "ISO/IEC 17825 certification."
            ),
            "steps": {
                "timing_analysis": ta_step,
                "spa": spa_step,
                "dpa_tvla": dpa_step,
            },
        }

        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(aggregate, f, ensure_ascii=False, indent=4)
        aggregate["report_file"] = str(report_path)

        return json.dumps(aggregate, indent=2)

    except Exception as e:
        return json.dumps({"error": f"ISO 17825 flow failed: {e}"})
