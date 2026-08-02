import logging
from typing import Any, Dict

import pandas as pd

from trace_analyzer.utils.path_utils import ensure_file_exists

logger = logging.getLogger(__name__)


def get_path_or_fail(settings: Dict[str, Any], key: str, label: str) -> str:
    """Resolve a path by key from a settings dict and ensure it exists.

    Args:
        settings: Dict that contains the path under `key`.
        key: The key to look up in `settings`.
        label: Human-friendly label for error messages (e.g., "Trace file").
    Returns:
        The resolved absolute path.

    Raises:
        ValueError or FileNotFoundError: When key missing or file missing.
    """
    path = (settings or {}).get(key)
    if not path:
        raise ValueError(f"Missing {label.lower()} in settings: '{key}'")

    try:
        return ensure_file_exists(path, label)
    except Exception as e:
        logger.error(f"{label} not found: {path} ({e})")
        raise


def load_features_dataset(features_file_path: str) -> pd.DataFrame:
    """Load a features CSV dataset and validate it is non-empty."""
    features_file = ensure_file_exists(features_file_path, "Features file")
    df = pd.read_csv(features_file)
    if df.empty:
        raise ValueError("Features dataset is empty")
    return df


def load_h5_traces(trace_file: str, *, require_labels: bool = True):
    """Load traces (+ optional labels) from a universal-schema H5 trace file."""
    if not str(trace_file).lower().endswith(".h5"):
        raise ValueError("Trace file must be an H5 (.h5) file.")

    resolved_path = ensure_file_exists(trace_file, "Trace file")

    try:
        import h5py  # type: ignore
        import numpy as np  # type: ignore
    except Exception as e:
        raise ImportError(f"Missing dependencies to read H5 traces: {e}") from e

    with h5py.File(resolved_path, "r") as h5f:
        traces = np.array(h5f["capture/traces"][:])

        labels = None
        if "target/labels" in h5f:
            labels = np.array(h5f["target/labels"][:])
        if require_labels and labels is None:
            trace_keys = []
            try:
                if "target" in h5f:
                    trace_keys = list(h5f["target"].keys())
            except Exception:
                pass
            raise ValueError(
                "H5 file is missing required labels dataset 'target/labels'. "
                f"Available target/*: {trace_keys}"
            )

        metadata_dict = {"fixed_label": 0, "random_label": 1}

        # Optional universal-schema fields used by CPA / key-recovery attacks.
        if "target/plaintexts/value" in h5f:
            metadata_dict["plaintexts"] = np.array(h5f["target/plaintexts/value"][:])
        if "target/ciphertexts/value" in h5f:
            metadata_dict["ciphertexts"] = np.array(h5f["target/ciphertexts/value"][:])
        if "target/keys/raw_key/value" in h5f:
            metadata_dict["key"] = np.array(h5f["target/keys/raw_key/value"][:])
        # Optional DPAcontest v4 RSM fields for known-mask first-order CPA.
        if "target/masks/value" in h5f:
            metadata_dict["mask"] = np.array(h5f["target/masks/value"][:])
        if "target/offsets/value" in h5f:
            metadata_dict["offsets"] = np.array(h5f["target/offsets/value"][:])
        if "target/rsm_mask_shift" in h5f:
            metadata_dict["rsm_mask_shift"] = int(np.array(h5f["target/rsm_mask_shift"][()]))

        return traces, labels, metadata_dict