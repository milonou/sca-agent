import h5py
import numpy as np
import logging
from typing import Any, Dict, Optional

from .structure_utils import (
    ensure_group,
    ensure_dataset,
    write_universal_groups,
)

logger = logging.getLogger(__name__)

class TargetLogToH5Converter:
    """
    Converts a structured target log file into an HDF5 file.
    """

    @staticmethod
    def hex_to_uint8_array(hexstr):
        """
        Converts a hex string to a uint8 numpy array.
        """
        if hexstr is None or hexstr == "":
            return np.zeros((0,), dtype=np.uint8)
        return np.frombuffer(bytes.fromhex(hexstr), dtype=np.uint8)

    def _parse_log(self, log_path: str):
        fixed_key = False
        fixed_plaintext = False
        raw_key_hex = None
        declared_num_traces = None

        plaintexts: Dict[int, str] = {}
        ciphertexts: Dict[int, str] = {}
        labels: Dict[int, int] = {}

        with open(log_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                if line.startswith("TARGET:NUM_TRACES:"):
                    declared_num_traces = int(line.split("TARGET:NUM_TRACES:")[1])
                elif line.startswith("TARGET:KEY_FIXED:"):
                    fixed_key = bool(int(line.split(":")[-1]))
                elif line.startswith("TARGET:PLAINTEXT_FIXED:"):
                    fixed_plaintext = bool(int(line.split(":")[-1]))
                elif line.startswith("TARGET:KEY:"):
                    raw_key_hex = line.split("TARGET:KEY:")[1]
                elif line.startswith("TRACE:"):
                    parts = line.split(":")
                    trace_id = int(parts[1])
                    field = parts[2]
                    value = parts[3] if len(parts) > 3 else ""

                    if field == "PT":
                        plaintexts[trace_id] = value
                    elif field == "CT":
                        ciphertexts[trace_id] = value
                    elif field == "LABEL":
                        labels[trace_id] = int(value)

        if not labels:
            raise ValueError("No TRACE entries with labels found in log")

        inferred_num_traces = max(labels.keys())
        if declared_num_traces is not None:
            if inferred_num_traces != declared_num_traces:
                logger.warning(
                    "Declared num_traces = %s, but inferred = %s",
                    declared_num_traces,
                    inferred_num_traces,
                )
            # Ensure arrays are large enough to hold the max trace id.
            num_traces = max(declared_num_traces, inferred_num_traces)
        else:
            num_traces = inferred_num_traces

        return {
            "num_traces": num_traces,
            "fixed_key": fixed_key,
            "fixed_plaintext": fixed_plaintext,
            "raw_key_hex": raw_key_hex,
            "plaintexts": plaintexts,
            "ciphertexts": ciphertexts,
            "labels": labels,
        }

    def _build_arrays(self, parsed: Dict[str, Any]):
        num_traces = int(parsed["num_traces"])
        plaintexts = parsed["plaintexts"]
        ciphertexts = parsed["ciphertexts"]
        labels = parsed["labels"]

        # Guard against logs that include trace ids beyond declared num_traces.
        max_id = -1
        if labels:
            max_id = max(max_id, max(labels.keys()))
        if plaintexts:
            max_id = max(max_id, max(plaintexts.keys()))
        if ciphertexts:
            max_id = max(max_id, max(ciphertexts.keys()))
        if max_id >= num_traces:
            num_traces = max_id + 1

        pt_list = [self.hex_to_uint8_array(plaintexts.get(i, "")) for i in range(num_traces)]
        max_pt_len = max(arr.size for arr in pt_list) if pt_list else 0
        pt_array = np.zeros((num_traces, max_pt_len), dtype=np.uint8)
        for i, arr in enumerate(pt_list):
            pt_array[i, : arr.size] = arr

        ct_list = [self.hex_to_uint8_array(ciphertexts.get(i, "")) for i in range(num_traces)]
        max_ct_len = max(arr.size for arr in ct_list) if ct_list else 0
        ct_array = np.zeros((num_traces, max_ct_len), dtype=np.uint8)
        for i, arr in enumerate(ct_list):
            ct_array[i, : arr.size] = arr

        label_array = np.zeros(num_traces, dtype=np.uint8)
        for i, v in labels.items():
            label_array[i] = v

        raw_key_hex = parsed.get("raw_key_hex")
        raw_key = self.hex_to_uint8_array(raw_key_hex) if raw_key_hex else np.zeros((0,), dtype=np.uint8)

        return pt_array, ct_array, label_array, raw_key

    def _write_target_extras(
        self,
        tgt: h5py.Group,
        *,
        pt_array: np.ndarray,
        ct_array: np.ndarray,
        label_array: np.ndarray,
        raw_key: np.ndarray,
        fixed_plaintext: bool,
        fixed_key: bool,
        overwrite: bool,
    ) -> None:
        pt = ensure_group(tgt, "plaintexts")
        if overwrite or "value" not in pt:
            ensure_dataset(pt, "value", data=pt_array)
        if overwrite or "fixed_plaintext" not in pt:
            ensure_dataset(pt, "fixed_plaintext", data=np.array(fixed_plaintext, dtype=bool))

        ct = ensure_group(tgt, "ciphertexts")
        if overwrite or "value" not in ct:
            ensure_dataset(ct, "value", data=ct_array)

        keys = ensure_group(tgt, "keys")
        raw_key_grp = ensure_group(keys, "raw_key")
        if overwrite or "value" not in raw_key_grp:
            ensure_dataset(raw_key_grp, "value", data=raw_key)
        if overwrite or "fixed_key" not in keys:
            ensure_dataset(keys, "fixed_key", data=np.array(fixed_key, dtype=bool))

        if overwrite or "labels" not in tgt:
            ensure_dataset(tgt, "labels", data=label_array)

    def convert(self, log_path, h5_path, ui_config: Optional[Dict[str, Any]] = None):
        """
        Converts a target log file to an HDF5 file.

        Args:
            log_path (str): Path to the input log file.
            h5_path (str): Path to the output HDF5 file.
            ui_config (dict, optional): Metadata UI config for universal schema.
        """
        ui_config = ui_config or {}
        parsed = self._parse_log(log_path)
        pt_array, ct_array, label_array, raw_key = self._build_arrays(parsed)

        num_traces = parsed["num_traces"]
        fixed_key = parsed["fixed_key"]
        fixed_plaintext = parsed["fixed_plaintext"]

        traces = np.zeros((num_traces, 0), dtype=np.float32)

        with h5py.File(h5_path, "w") as h5:
            write_universal_groups(
                h5,
                traces=traces,
                labels=label_array,
                ui_config=ui_config,
            )

            tgt = ensure_group(h5, "target")
            self._write_target_extras(
                tgt,
                pt_array=pt_array,
                ct_array=ct_array,
                label_array=label_array,
                raw_key=raw_key,
                fixed_plaintext=fixed_plaintext,
                fixed_key=fixed_key,
                overwrite=True,
            )

        logger.info("Target HDF5 written to: %s", h5_path)

    def append_to_h5(self, log_path: str, h5_path: str) -> None:
        parsed = self._parse_log(log_path)
        pt_array, ct_array, label_array, raw_key = self._build_arrays(parsed)

        num_traces = parsed["num_traces"]
        fixed_key = parsed["fixed_key"]
        fixed_plaintext = parsed["fixed_plaintext"]

        with h5py.File(h5_path, "r+") as h5:
            tgt = ensure_group(h5, "target")
            if "num_traces" in tgt:
                existing_num = int(np.array(tgt["num_traces"]))
                if existing_num != num_traces:
                    raise ValueError(
                        f"Target log num_traces ({num_traces}) does not match existing H5 ({existing_num})."
                    )
            self._write_target_extras(
                tgt,
                pt_array=pt_array,
                ct_array=ct_array,
                label_array=label_array,
                raw_key=raw_key,
                fixed_plaintext=fixed_plaintext,
                fixed_key=fixed_key,
                overwrite=False,
            )

        logger.info("Target log data appended to: %s", h5_path)