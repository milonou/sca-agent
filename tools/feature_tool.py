"""
LangChain tools for producing/registering the features CSV that SCA-ML-* attacks
(Random Forest, SVM, MLP, CNN, and their *-AUTO variants) require.

- extract_features  : derive a features CSV from an already-registered .h5 trace file
- register_features : register a features CSV the user already has, as-is
"""
import json
import shutil
from pathlib import Path

from langchain.tools import tool

from config.settings import FEATURES


@tool
def extract_features(trace_file: str, name: str = "") -> str:
    """
    Extract the statistical features (mean, kurtosis, kurtosis-freq, median, median-freq)
    that SCA-ML-* attacks need, from an H5 trace file. Produces a features CSV.

    Use this when the user wants to run an ML attack (SCA-ML-RF, SCA-ML-SVM, SCA-ML-CNN,
    SCA-ML-MLP, or their *-AUTO variants) but only has a raw .h5 trace file and no features
    CSV yet. If they already have a features CSV, use register_features instead.

    Args:
      trace_file: path to a registered .h5 trace file (from list_datasets/register_dataset)
      name: desired base filename for the output CSV (without extension); defaults to the trace file's name

    Output: JSON with the features_file path, to pass to run_toolbox_attack for SCA-ML-* attacks.
    """
    src = Path(trace_file)
    if not src.exists():
        return json.dumps({"error": f"Trace file not found: {trace_file}"})
    if src.suffix.lower() != ".h5":
        return json.dumps({"error": "trace_file must be a .h5 file. Use register_dataset to convert first."})

    FEATURES.mkdir(parents=True, exist_ok=True)
    dest_stem = name or src.stem
    dest_path = FEATURES / f"{dest_stem}.csv"

    try:
        from trace_analyzer.preprocessing.preprocessing import compute_features_from_h5
        compute_features_from_h5(str(dest_path), str(src))
    except Exception as e:
        return json.dumps({"error": f"Feature extraction failed: {e}"})

    return json.dumps({
        "status": "extracted",
        "trace_file": str(src),
        "features_file": str(dest_path),
        "message": (
            f"Features extracted to '{dest_path}'. "
            f"Pass this FULL path as features_file to run_toolbox_attack "
            f"(do not pass only the basename '{dest_path.name}')."
        ),
    }, indent=2)


@tool
def register_features(source_path: str, name: str = "") -> str:
    """
    Register a features CSV the user already has (e.g. just uploaded), so it can be
    used directly in run_toolbox_attack for SCA-ML-* attacks without extraction.

    Args:
      source_path: full path to the features CSV on disk
      name: desired base filename in the features directory (without extension); defaults to the source file's name

    Output: confirmation with the registered features_file path.
    """
    source_path = source_path.strip()
    if not source_path:
        return json.dumps({"error": "source_path is required."})

    src = Path(source_path)
    if not src.exists():
        return json.dumps({"error": f"File not found: {source_path}"})
    if src.suffix.lower() != ".csv":
        return json.dumps({"error": f"Unsupported format '{src.suffix}'. A features file must be .csv."})
    if src.stat().st_size == 0:
        return json.dumps({"error": "Features file is empty."})

    FEATURES.mkdir(parents=True, exist_ok=True)
    dest_stem = name or src.stem
    dest_path = FEATURES / f"{dest_stem}.csv"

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
        "features_file": str(dest_path),
        "message": f"Features file registered as '{dest_path.name}'. Use this as features_file in run_toolbox_attack.",
    }, indent=2)
