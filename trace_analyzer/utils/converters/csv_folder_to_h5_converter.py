import argparse
import logging
import os
import re
from glob import glob
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd


from .structure_utils import write_universal_groups


logger = logging.getLogger(__name__)


class CsvFolderToH5Converter:
    """Converts a folder of CSV traces into a structured HDF5 file."""

    def __init__(self):
        self.format_version = "1.0"
        # Default pattern: match an integer inside parentheses, e.g. "trace_(123).csv" -> 123
        self._default_paren_index_regex = re.compile(r"\((\d+)\)")

    def convert(
        self,
        csv_folder_path: str,
        h5_file_path: str,
        data_column: Optional[str] = None,
        ui_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Convert a folder of CSV files into an HDF5 file compatible with the SCA toolbox.

        Args:
            csv_folder_path: Path to the folder containing CSV trace files.
            h5_file_path: Destination path for the generated HDF5 file.
            data_column: Optional column name to use for trace samples.
            ui_config: Optional configuration dictionary.
        """

        csv_folder = os.path.abspath(csv_folder_path)
        if not os.path.isdir(csv_folder):
            raise ValueError(f"CSV folder does not exist: {csv_folder_path}")


        stacked_traces, labels = self._extract_traces_and_labels_from_csv(
            csv_folder,
            data_column,
            ui_config,
        )

        logger.info(f"Creating HDF5 file at {h5_file_path}")
        with h5py.File(h5_file_path, "w") as h5_file:
            write_universal_groups(
                h5_file,
                traces=stacked_traces,
                labels=labels,
                ui_config=ui_config or {},
            )

    def _extract_traces_and_labels_from_csv(
        self,
        csv_folder: str,
        data_column: Optional[str],
        config: Dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray]:
        config = config or {}
        csv_files = self._collect_csv_files(csv_folder, "*.csv")
        if not csv_files:
            raise ValueError(f"No CSV files found in {csv_folder}")

        ordered = self._order_csv_files(csv_files)
        csv_files = [p for (p, _idx) in ordered]
        trace_indices = [idx for (_p, idx) in ordered]

        logger.info(f"Found {len(csv_files)} CSV files. Beginning conversion...")


        traces: List[np.ndarray] = []

        for csv_file in csv_files:
            measurements = self._read_trace_file(csv_file, data_column, "float32")
            traces.append(measurements)

        stacked_traces = np.stack(traces, axis=0)
        self._print_conversion_summary(num_traces=stacked_traces.shape[0], trace_length=stacked_traces.shape[1])

        labels = self._build_labels(
            n_traces=int(stacked_traces.shape[0]),
            config=config,
            sample_file_names=None,
            trace_indices=trace_indices if trace_indices and all(i is not None for i in trace_indices) else None,
        )

        return stacked_traces, labels

    def _build_labels(
        self,
        *,
        n_traces: int,
        config: Dict[str, Any],
        sample_file_names: Optional[List[str]],
        trace_indices: Optional[List[Optional[int]]],
    ) -> np.ndarray:
        labels = np.zeros((n_traces,), dtype=np.uint8)

        if trace_indices and all(i is not None for i in trace_indices):
            for i, idx in enumerate(trace_indices):
                labels[i] = 1 if int(idx) % 2 == 1 else 0  # type: ignore[arg-type]
            return labels

        # Odd indices are random (1) and are stacked first; assume sequential ordering.
        odd_count = (n_traces + 1) // 2
        labels[:odd_count] = 1
        return labels

    def _collect_csv_files(self, folder: str, pattern: str) -> List[str]:
        search_pattern = os.path.join(folder, pattern)
        files = sorted(glob(search_pattern))
        logger.info(f"Collecting CSV files with pattern {search_pattern}: {len(files)} found")
        return files

    def _extract_parentheses_index(self, file_path: str) -> Optional[int]:
        base = os.path.basename(file_path)
        m = self._default_paren_index_regex.search(base)
        if not m:
            return None
        try:
            return int(m.group(1))
        except Exception:
            return None

    def _order_csv_files(
        self,
        csv_files: List[str],
    ) -> List[Tuple[str, Optional[int]]]:
        """
        Return a list of (path, idx) ordered deterministically.

        If every file contains an integer inside parentheses, we can enforce a numeric order.
        Otherwise, we keep the existing glob-sorted order and set idx=None.
        """
        indexed: List[Tuple[str, Optional[int]]] = [(p, self._extract_parentheses_index(p)) for p in csv_files]
        if not indexed:
            return []

        # If any file is missing a parentheses index, keep the original order.
        if any(idx is None for (_p, idx) in indexed):
            return [(p, None) for p in csv_files]

        # Odd indices first (random), then even (fixed); both ascending.
        odds = sorted((p for p in indexed if int(p[1]) % 2 == 1), key=lambda t: int(t[1]))  # type: ignore[arg-type]
        evens = sorted((p for p in indexed if int(p[1]) % 2 == 0), key=lambda t: int(t[1]))  # type: ignore[arg-type]
        ordered = odds + evens
        logger.info(f"Ordered CSV files (odd then even): {ordered}")
        return ordered

    def _read_trace_file(
        self,
        file_path: str,
        data_column: Optional[str],
        data_dtype: np.dtype,
    ) -> np.ndarray:
        logger.debug(f"Reading trace file: {file_path}")

        df = pd.read_csv(file_path)

        if df.empty:
            raise ValueError(f"CSV file has no data: {file_path}")

        if data_column is not None:
            if data_column not in df.columns:
                raise ValueError(f"Configured data column '{data_column}' not found in {file_path}")
            measurement_series = pd.to_numeric(df[data_column], errors="coerce")
        else:
            # Requested behavior: use ONLY the last column (not the first numeric column).
            # We still coerce to numeric; if coercion introduces NaNs, we fail loudly so the
            # user doesn't get silent row-count changes.
            last_col_name = df.columns[-1]
            measurement_series = pd.to_numeric(df[last_col_name], errors="coerce")

        # Drop any leading NaNs (common for units rows / blank rows after the header).
        first_valid = measurement_series.first_valid_index()
        if first_valid is None:
            raise ValueError(f"No numeric samples found in selected column for {file_path}")
        measurement_series = measurement_series.loc[first_valid:]

        if measurement_series.isna().any():
            nan_count = int(measurement_series.isna().sum())
            raise ValueError(
                f"Non-numeric values found in selected column for {file_path} "
                f"(column='{data_column or df.columns[-1]}'): "
                f"{nan_count} NaN(s) after coercion. "
                "Fix the CSV or set 'data_column' explicitly."
            )

        if measurement_series.empty:
            raise ValueError(
                f"Selected data column contains no numeric data in {file_path}"
            )

        return measurement_series.to_numpy(dtype=data_dtype)

    def _print_conversion_summary(self, num_traces: int, trace_length: int) -> None:
        logger.info("\n" + "=" * 50)
        logger.info("CSV TO HDF5 CONVERSION SUMMARY")
        logger.info("=" * 50)
        logger.info(f"Number of traces: {num_traces}")
        logger.info(f"Samples per trace: {trace_length}")
        logger.info("HDF5 structure: capture/traces, target/labels, analysis/*, metadata/*")
        logger.info("=" * 50)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a folder of CSV trace files into an HDF5 file for SCA analysis.",
    )
    parser.add_argument("input_folder", help="Folder containing CSV trace files")
    parser.add_argument("--output", required=True, help="Output HDF5 file path")
    parser.add_argument(
        "--data-column",
        help="Explicit column name to use for trace samples",
    )

    args = parser.parse_args()

    config: Dict[str, Any] = {
        "data_column": args.data_column,
    }

    converter = CsvFolderToH5Converter()
    converter.convert(args.input_folder, args.output, config)


if __name__ == "__main__":
    main()

