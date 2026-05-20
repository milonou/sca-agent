"""
LangChain tools for dataset discovery and registration.

- list_datasets   : list all trace files available in io/inputs/datasets/
- register_dataset: copy or convert an external trace file into io/inputs/datasets/

Supported input formats and how they are handled:
  .h5 / .hdf5   → copied as-is (ready to use)
  .csv          → copied as-is (SCA-Toolbox can read CSV directly)
  .mat          → converted to .h5 via MatToH5Converter
  .log / .txt   → converted to .h5 via TargetLogToH5Converter
"""
import json
import shutil
from pathlib import Path

from langchain.tools import tool

from config.settings import DATASETS

H5_EXTENSIONS  = {".h5", ".hdf5"}
ALL_EXTENSIONS = {".h5", ".hdf5", ".csv", ".mat", ".log", ".txt"}
CONVERT_TO_H5  = {".mat", ".log", ".txt"}


def _describe_h5(path: Path) -> dict:
    try:
        import h5py
        with h5py.File(path, "r") as f:
            return {"keys": list(f.keys()), "size_mb": round(path.stat().st_size / 1e6, 2)}
    except Exception:
        return {"size_mb": round(path.stat().st_size / 1e6, 2)}


def _convert_mat(src: Path, dest_stem: str) -> Path:
    from trace_analyzer.utils.converters.mat_to_h5_converter import MatToH5Converter
    h5_path = DATASETS / (dest_stem + ".h5")
    MatToH5Converter().convert(str(src), str(h5_path))
    return h5_path


def _convert_log(src: Path, dest_stem: str) -> Path:
    from trace_analyzer.utils.converters.target_log_to_h5_converter import TargetLogToH5Converter
    h5_path = DATASETS / (dest_stem + ".h5")
    TargetLogToH5Converter().convert(str(src), str(h5_path))
    return h5_path


@tool
def list_datasets(filter: str = "") -> str:
    """
    List all trace dataset files available in io/inputs/datasets/.
    Supports .h5, .hdf5, .csv (ready to use) and .mat, .log, .txt (need conversion).

    Input: optional filter string to search file names (e.g. "aes", "tvla", "stm32").
           Leave empty to list all files.
    Output: JSON list of datasets. Files with "needs_conversion": true must be passed
            to register_dataset first before they can be used in run_toolbox_attack.
    """
    DATASETS.mkdir(parents=True, exist_ok=True)
    files = [
        f for f in DATASETS.iterdir()
        if f.is_file() and f.suffix.lower() in ALL_EXTENSIONS
    ]

    if filter:
        files = [f for f in files if filter.lower() in f.name.lower()]

    if not files:
        msg = "No dataset files found"
        if filter:
            msg += f" matching '{filter}'"
        msg += f" in {DATASETS}. Use register_dataset to add one."
        return json.dumps({"datasets": [], "message": msg})

    datasets = []
    for f in sorted(files):
        ext = f.suffix.lower()
        needs_conversion = ext in CONVERT_TO_H5
        entry = {
            "name": f.name,
            "format": ext.lstrip(".").upper(),
            "path": str(f),
            "needs_conversion": needs_conversion,
        }
        if ext in H5_EXTENSIONS:
            entry.update(_describe_h5(f))
        else:
            entry["size_mb"] = round(f.stat().st_size / 1e6, 2)
        if needs_conversion:
            entry["action_required"] = (
                f"Call register_dataset with source_path='{f}' to convert to .h5 before use."
            )
        datasets.append(entry)

    return json.dumps({"datasets": datasets, "count": len(datasets)}, indent=2)


@tool
def register_dataset(request: str) -> str:
    """
    Register a new trace dataset so the agent can use it for attacks.
    Copies or converts the file into io/inputs/datasets/.

    Supported formats:
      - .h5 / .hdf5 : copied as-is, ready to use immediately
      - .csv         : copied as-is, ready to use immediately
      - .mat         : converted to .h5 using the MAT-to-HDF5 converter
                       (requires 'traces_fixed' and 'traces_random' fields)
      - .log / .txt  : converted to .h5 using the target log converter
                       (log must follow TARGET:/TRACE: format)

    Input must be a JSON string with:
      - source_path (required): full path to the file on disk
      - name        (optional): desired base filename in datasets/ (without extension)

    Example inputs:
      {"source_path": "C:/traces/aes_tvla.h5"}
      {"source_path": "C:/traces/aes_tvla.mat", "name": "aes_tvla_smartcard"}
      {"source_path": "C:/traces/capture.log",  "name": "aes_stm32_capture"}

    Output: confirmation with the registered file path ready to use in run_toolbox_attack.
    """
    try:
        req = json.loads(request)
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"Invalid JSON: {e}"})

    source_path = req.get("source_path", "").strip()
    if not source_path:
        return json.dumps({"error": "source_path is required."})

    src = Path(source_path)
    if not src.exists():
        return json.dumps({"error": f"File not found: {source_path}"})

    ext = src.suffix.lower()
    if ext not in ALL_EXTENSIONS:
        return json.dumps({
            "error": (
                f"Unsupported format '{src.suffix}'. "
                f"Accepted: .h5, .hdf5 (ready), .csv (ready), "
                f".mat (auto-converted), .log/.txt (auto-converted)."
            )
        })

    DATASETS.mkdir(parents=True, exist_ok=True)
    dest_stem = req.get("name", src.stem)

    # ── Formats that need conversion → H5 ─────────────────────────
    if ext in CONVERT_TO_H5:
        try:
            if ext == ".mat":
                dest_path = _convert_mat(src, dest_stem)
                action = "converted .mat → .h5"
            else:
                dest_path = _convert_log(src, dest_stem)
                action = "converted log → .h5"

            return json.dumps({
                "status": "registered_and_converted",
                "action": action,
                "original": str(src),
                "registered_as": str(dest_path),
                "use_path": str(dest_path),
                "size_mb": round(dest_path.stat().st_size / 1e6, 2),
                "message": (
                    f"File {action} and saved as '{dest_path.name}'. "
                    f"Use this path in run_toolbox_attack: {dest_path}"
                ),
            }, indent=2)
        except Exception as e:
            return json.dumps({"error": f"Conversion failed: {e}"})

    # ── Formats copied as-is (.h5, .hdf5, .csv) ───────────────────
    dest_name = dest_stem + ext
    dest_path = DATASETS / dest_name

    if dest_path.exists():
        return json.dumps({
            "status": "already_exists",
            "path": str(dest_path),
            "message": f"'{dest_name}' already exists. Use it directly or choose a different name.",
        })

    shutil.copy2(src, dest_path)
    return json.dumps({
        "status": "registered",
        "original": str(src),
        "registered_as": str(dest_path),
        "use_path": str(dest_path),
        "size_mb": round(dest_path.stat().st_size / 1e6, 2),
        "message": f"Dataset registered as '{dest_name}'. Use this path in run_toolbox_attack: {dest_path}",
    }, indent=2)
