from datetime import datetime
from typing import Any, Callable, Dict, Iterable, Optional

import h5py
import numpy as np

from trace_analyzer.io.h5_schema import load_h5_schema_template_from_package


def set_attributes(group, attrs: Dict):
    for key, value in attrs.items():
        if value is not None:
            group.attrs[key] = value


def ensure_dataset(group, name: str, data, **kwargs):
    if name in group:
        del group[name]
    if isinstance(data, list):
        data = data if data else []
    group.create_dataset(name, data=data, **kwargs)


def ensure_group(parent, name: str):
    return parent[name] if name in parent else parent.create_group(name)


def delete_if_exists(group, names: Iterable[str]):
    for name in names:
        if name in group:
            del group[name]

def write_scalar(group: h5py.Group, name: str, value, dtype=None):
    arr = np.array(value)
    if dtype is not None:
        arr = arr.astype(dtype)
    ensure_dataset(group, name, data=arr)

def write_str(group: h5py.Group, name: str, value: str):
    dt = h5py.string_dtype("utf-8")
    ensure_dataset(group, name, data=np.array(str(value), dtype=dt))

def write_universal_groups(
    h5_file: h5py.File,
    *,
    traces: np.ndarray,
    labels: np.ndarray,
    ui_config: Dict[str, Any],
) -> None:

    tmpl = load_h5_schema_template_from_package()
    n_traces = int(traces.shape[0])

    # capture/
    capture = ensure_group(h5_file, "capture")
    write_scalar(capture, "num_traces", n_traces, dtype=np.int64)
    ensure_dataset(capture, "traces", data=traces, compression="gzip", compression_opts=9)

    sampling_info = ensure_group(capture, "sampling_info")
    capture_cfg = ui_config.get("capture", {}) or {}
    sampling_cfg = capture_cfg.get("sampling_info", {}) or {}
    if "sample_rate" in sampling_cfg:
        write_scalar(sampling_info, "sample_rate", sampling_cfg.get("sample_rate", 0), dtype=np.int64)
    if "resolution_bits" in sampling_cfg:
        write_scalar(sampling_info, "resolution_bits", sampling_cfg.get("resolution_bits", 0), dtype=np.int64)
    if "low_pass_filter_hz" in sampling_cfg:
        write_scalar(sampling_info, "low_pass_filter_hz", sampling_cfg.get("low_pass_filter_hz", 0), dtype=np.int64)
    if "band_pass_filter_hz" in sampling_cfg:
        ensure_dataset(sampling_info, "band_pass_filter_hz", data=np.array(sampling_cfg.get("band_pass_filter_hz")))

    hardware = ensure_group(capture, "hardware")
    hardware_cfg = capture_cfg.get("hardware", {}) or {}
    if "model" in hardware_cfg:
        write_str(hardware, "model", str(hardware_cfg.get("model")))
    if "probe_type" in hardware_cfg:
        write_str(hardware, "probe_type", str(hardware_cfg.get("probe_type")))

    # target/
    target = ensure_group(h5_file, "target")
    write_scalar(target, "num_traces", n_traces, dtype=np.int64)
    ensure_dataset(target, "labels", data=np.array(labels, dtype=np.uint8), compression="gzip", compression_opts=9)

    # analysis/
    analysis = ensure_group(h5_file, "analysis")
    analysis_cfg = ui_config.get("analysis", {}) or {}
    write_str(analysis, "distinguisher", str(analysis_cfg.get("distinguisher", "None")))
    write_str(analysis, "segmentation", str(analysis_cfg.get("segmentation", "None")))
    write_str(analysis, "clustering", str(analysis_cfg.get("clustering", "None")))
    write_str(analysis, "leakage_model", str(analysis_cfg.get("leakage_model", "None")))
    write_str(analysis, "preprocessing", str(analysis_cfg.get("preprocessing", "None")))

    # metadata/
    meta = ensure_group(h5_file, "metadata")
    md = ui_config.get("metadata", {}) or {}
    write_str(meta, "format_version", str(tmpl.get("format_version", "1.0")))
    write_str(meta, "creation_timestamp", datetime.now().isoformat())
    if "experiment_name" in md:
        write_str(meta, "experiment_name", str(md.get("experiment_name")))
    if "notes" in md:
        write_str(meta, "notes", str(md.get("notes")))
    if "tool_version" in md:
        write_str(meta, "tool_version", str(md.get("tool_version")))
        


def write_mat_target_extras(
    target_group: h5py.Group,
    *,
    mat_data: Dict[str, Any],
    field_mappings: Dict[str, Any],
) -> None:
    plaintexts = mat_data.get(field_mappings.get("plaintexts", "plaintexts"))
    if plaintexts is not None:
        ptg = ensure_group(target_group, "plaintexts")
        ensure_dataset(ptg, "value", data=np.array(plaintexts), compression="gzip", compression_opts=9)
        ensure_dataset(ptg, "fixed_plaintext", data=np.array(False, dtype=bool))

    ciphertexts = mat_data.get(field_mappings.get("ciphertexts", "ciphertexts"))
    if ciphertexts is not None:
        ctg = ensure_group(target_group, "ciphertexts")
        ensure_dataset(ctg, "value", data=np.array(ciphertexts), compression="gzip", compression_opts=9)

    key_field = field_mappings.get("key", "key")
    if key_field in mat_data:
        keys_g = ensure_group(target_group, "keys")
        raw_key_g = ensure_group(keys_g, "raw_key")
        ensure_dataset(raw_key_g, "value", data=np.array(mat_data[key_field], dtype=np.uint8))
        ensure_dataset(keys_g, "fixed_key", data=np.array(True, dtype=bool))

