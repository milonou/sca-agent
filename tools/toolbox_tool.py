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

# These attacks classify from a pre-extracted features CSV (target_settings["features_file"])
# instead of a raw trace file (target_settings["trace_file"]).
ML_ATTACK_CODES = {
    "SCA-ML-RF", "SCA-ML-SVM", "SCA-ML-CNN", "SCA-ML-MLP",
    "SCA-ML-RF-AUTO", "SCA-ML-SVM-AUTO", "SCA-ML-CNN-AUTO", "SCA-ML-MLP-AUTO",
}


def _build_config(
    attack_code: str,
    trace_file: str = "",
    features_file: str = "",
    model_file: str = "",
    algorithm: str = "Unknown",
    hardware_platform: str = "Unknown",
    custom_settings: dict | None = None,
) -> dict:
    settings = dict(ATTACK_DEFAULTS.get(attack_code, {}))
    if custom_settings:
        settings.update(custom_settings)

    target_settings = {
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
    }
    if trace_file:
        target_settings["trace_file"] = trace_file
    if features_file:
        target_settings["features_file"] = features_file
    if model_file:
        target_settings["model_file"] = model_file

    return {
        "target_settings": target_settings,
        "attack_settings": {attack_code: settings},
        "type": attack_code,
    }


def _run_attack_core(
    attack_code: str,
    trace_file: str = "",
    features_file: str = "",
    model_file: str = "",
    algorithm: str = "Unknown",
    hardware: str = "Unknown",
    settings: dict | None = None,
) -> dict:
    """Plain-Python core of run_toolbox_attack, returning a dict instead of a JSON string.

    Used both by the run_toolbox_attack tool and by other in-process callers (e.g. the
    ISO 17825 flow orchestrator) that already have typed args and don't need to round-trip
    through the @tool JSON-string/pydantic-validation layer.
    """
    if attack_code not in VALID_ATTACK_CODES:
        return {"error": f"Unknown attack code '{attack_code}'. Valid codes: {VALID_ATTACK_CODES}"}

    if attack_code in ML_ATTACK_CODES:
        if not features_file:
            return {
                "error": f"{attack_code} requires features_file. Call extract_features on a "
                         "registered .h5 trace first, or register_features if you already have a CSV."
            }
    elif not trace_file:
        return {"error": "trace_file is required."}

    config = _build_config(
        attack_code=attack_code,
        trace_file=trace_file,
        features_file=features_file,
        model_file=model_file,
        algorithm=algorithm,
        hardware_platform=hardware,
        custom_settings=settings,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config_path = ATTACKS_DIR / f"agent_config_{timestamp}.json"
    ATTACKS_DIR.mkdir(parents=True, exist_ok=True)

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=4)

    try:
        from trace_analyzer.attacks.attack_factory import create_attack

        attack = create_attack(config)
        result = attack.execute()

        report_path = REPORTS / f"report_{attack_code}_{timestamp}.json"
        REPORTS.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(result if isinstance(result, dict) else {"result": str(result)}, f, indent=4)

        return {
            "status": "success",
            "attack_code": attack_code,
            "config_file": str(config_path),
            "report_file": str(report_path),
            "summary": result if isinstance(result, dict) else str(result),
        }

    except ImportError as e:
        return {
            "status": "toolbox_import_error",
            "message": f"Could not import the trace_analyzer package bundled in this repo: {e}",
            "config_written": str(config_path),
            "config": config,
        }
    except Exception as e:
        return {"error": str(e), "config_file": str(config_path)}


@tool
def run_toolbox_attack(
    attack_code: str,
    trace_file: str = "",
    features_file: str = "",
    model_file: str = "",
    algorithm: str = "Unknown",
    hardware: str = "Unknown",
    settings: dict | None = None,
) -> str:
    """
    Run a side-channel attack using the SCA-Toolbox (trace_analyzer package).

    Args:
      attack_code: one of SCA-STAT-TVLA, SCA-POWER-SPA, SCA-POWER-DPA, SCA-POWER-CPA,
                   SCA-ML-RF, SCA-ML-SVM, SCA-ML-CNN, SCA-ML-MLP, SCA-ML-RF-AUTO,
                   SCA-ML-SVM-AUTO, SCA-ML-CNN-AUTO, SCA-ML-MLP-AUTO
      trace_file: path to the HDF5 trace file (.h5) inside io/inputs/datasets/.
                  Required for SCA-STAT-TVLA / SCA-POWER-* attacks.
      features_file: path to a features CSV (from extract_features or register_features).
                     Required for all SCA-ML-* attacks instead of trace_file.
      model_file: path to a pre-trained model (from register_model), e.g. a .pkl for
                  SCA-ML-RF/SVM/MLP. When given, pass settings: {"retrain": false} (or
                  omit retrain) to evaluate it directly instead of training a new one.
      algorithm: cryptographic algorithm name, e.g. "AES", "DES", "SM4"
      hardware: hardware platform, e.g. "STM32F103", "Smart Card 7816"
      settings: optional dict with attack-specific parameter overrides. For SCA-ML-*
                attacks with no model_file, pass {"retrain": true}.

    Output: JSON with the attack result summary and path to the generated report.
    """
    return json.dumps(
        _run_attack_core(
            attack_code=attack_code,
            trace_file=trace_file,
            features_file=features_file,
            model_file=model_file,
            algorithm=algorithm,
            hardware=hardware,
            settings=settings,
        ),
        indent=2,
    )
