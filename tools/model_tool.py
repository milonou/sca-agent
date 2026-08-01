"""
LangChain tool: register a pre-trained model so it can be used directly in
run_toolbox_attack (as model_file) instead of training a new one.
"""
import json
import shutil
from pathlib import Path

from langchain.tools import tool

from config.settings import MODELS

MODEL_EXTENSIONS = {".pkl", ".h5", ".pth"}


@tool
def register_model(source_path: str, name: str = "") -> str:
    """
    Register a pre-trained model file the user already has, so it can be passed as
    model_file to run_toolbox_attack for SCA-ML-* attacks (skips training, evaluates
    the existing model instead).

    Args:
      source_path: full path to the model file on disk (.pkl for sklearn RF/SVM/MLP,
                   .h5 for a TensorFlow CNN, .pth for a PyTorch model)
      name: desired base filename in the models directory (without extension); defaults to the source file's name

    Output: confirmation with the registered model_file path.
    """
    source_path = source_path.strip()
    if not source_path:
        return json.dumps({"error": "source_path is required."})

    src = Path(source_path)
    if not src.exists():
        return json.dumps({"error": f"File not found: {source_path}"})

    ext = src.suffix.lower()
    if ext not in MODEL_EXTENSIONS:
        return json.dumps({
            "error": f"Unsupported format '{src.suffix}'. Accepted: .pkl (sklearn), .h5 (TensorFlow), .pth (PyTorch)."
        })

    MODELS.mkdir(parents=True, exist_ok=True)
    dest_stem = name or src.stem
    dest_path = MODELS / f"{dest_stem}{ext}"

    if dest_path.exists():
        return json.dumps({
            "status": "already_exists",
            "path": str(dest_path),
            "message": f"'{dest_path.name}' already exists. Use it directly or choose a different name.",
        })

    shutil.copy2(src, dest_path)
    return json.dumps({
        "status": "registered",
        "original": str(src),
        "registered_as": str(dest_path),
        "model_file": str(dest_path),
        "message": f"Model registered as '{dest_path.name}'. Use this as model_file in run_toolbox_attack "
                   f"(with settings: {{\"retrain\": false}} or omitted).",
    }, indent=2)
