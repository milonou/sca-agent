"""
LangChain tool: run SCA-Toolbox attacks via the trace_analyzer package.
Builds the attack_config.json and invokes the attack factory.
"""
import json
import uuid
from datetime import datetime
from pathlib import Path

from langchain.tools import tool

from config.settings import ATTACKS_DIR, REPORTS, DATASETS, ATTACK_DEFAULTS

VALID_ATTACK_CODES = [
    "SCA-STAT-TVLA",
    "SCA-STAT-CPA",
    "SCA-POWER-SPA",
    "SCA-POWER-DPA",
    "SCA-POWER-CPA",
    "SCA-ML-RF",
    "SCA-ML-SVM",
    "SCA-ML-CNN",
    "SCA-ML-MLP",
    "SCA-ML-RF-AUTO",
    "SCA-ML-SVM-AUTO",
    "SCA-ML-CNN-AUTO",
    "SCA-ML-MLP-AUTO",
]


def _build_config(
    attack_code: str,
    trace_file: str,
    algorithm: str = "Unknown",
    hardware_platform: str = "Unknown",
    custom_settings: dict | None = None,
) -> dict:
    settings = dict(ATTACK_DEFAULTS.get(attack_code, {}))
    if custom_settings:
        settings.update(custom_settings)

    return {
        "target_settings": {
            "assessed_system": {
                "mitigations": {"type": "None", "description": "No mitigations applied."},
                "hardware_platform": hardware_platform,
                "software_version": "1.0",
                "operating_system": "Unknown",
                "algorithm": algorithm,
                "performed_functional_verification": False,
                "project_id": str(uuid.uuid4())[:24],
                "component_id": "1",
                "tool_id": "SE-1",
                "layer": "DEVICE",
            },
            "report_directory": str(REPORTS) + "/",
            "trace_file": trace_file,
        },
        "attack_settings": {attack_code: settings},
        "type": attack_code,
    }


@tool
def run_toolbox_attack(attack_request: str) -> str:
    """
    Run a side-channel attack using the SCA-Toolbox (trace_analyzer package).

    Input must be a JSON string with the following fields:
      - attack_code  (required): one of SCA-STAT-TVLA, SCA-STAT-CPA, SCA-POWER-SPA,
                     SCA-POWER-DPA, SCA-POWER-CPA, SCA-ML-RF, SCA-ML-SVM,
                     SCA-ML-CNN, SCA-ML-MLP, SCA-ML-RF-AUTO, SCA-ML-SVM-AUTO,
                     SCA-ML-CNN-AUTO, SCA-ML-MLP-AUTO
      - trace_file   (required): path to the HDF5 trace file (.h5) inside io/inputs/datasets/
      - algorithm    (optional): cryptographic algorithm name, e.g. "AES", "DES", "SM4"
      - hardware     (optional): hardware platform, e.g. "STM32F103", "Smart Card 7816"
      - settings     (optional): JSON object with attack-specific parameter overrides

    Output: JSON with the attack result summary and path to the generated report.

    Example input:
    {"attack_code": "SCA-STAT-TVLA", "trace_file": "io/inputs/datasets/aes_traces.h5",
     "algorithm": "AES", "hardware": "STM32F103"}
    """
    try:
        req = json.loads(attack_request)
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"Invalid JSON input: {e}"})

    attack_code = req.get("attack_code", "")
    trace_file  = req.get("trace_file", "")

    if attack_code not in VALID_ATTACK_CODES:
        return json.dumps({"error": f"Unknown attack code '{attack_code}'. Valid codes: {VALID_ATTACK_CODES}"})
    if not trace_file:
        return json.dumps({"error": "trace_file is required."})

    config = _build_config(
        attack_code=attack_code,
        trace_file=trace_file,
        algorithm=req.get("algorithm", "Unknown"),
        hardware_platform=req.get("hardware", "Unknown"),
        custom_settings=req.get("settings"),
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config_path = ATTACKS_DIR / f"agent_config_{timestamp}.json"
    ATTACKS_DIR.mkdir(parents=True, exist_ok=True)

    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)

    try:
        from trace_analyzer.attacks.attack_factory import AttackFactory
        from trace_analyzer.attacks.registry import ATTACK_CLASS_REGISTRY

        attack_cls = ATTACK_CLASS_REGISTRY.get(attack_code)
        if attack_cls is None:
            return json.dumps({"error": f"Attack class not found for code: {attack_code}"})

        attack = attack_cls(config)
        result = attack.execute()

        report_path = REPORTS / f"report_{attack_code}_{timestamp}.json"
        REPORTS.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w") as f:
            json.dump(result if isinstance(result, dict) else {"result": str(result)}, f, indent=4)

        return json.dumps({
            "status": "success",
            "attack_code": attack_code,
            "config_file": str(config_path),
            "report_file": str(report_path),
            "summary": result if isinstance(result, dict) else str(result),
        }, indent=2)

    except ImportError:
        return json.dumps({
            "status": "toolbox_not_installed",
            "message": "trace_analyzer package is not installed. "
                       "Run: pip install -e '../SCA-Toolbox-1'",
            "config_written": str(config_path),
            "config": config,
        }, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e), "config_file": str(config_path)})
