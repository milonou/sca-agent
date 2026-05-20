import logging
from typing import Any, Dict, Optional, Tuple
from trace_analyzer.core.config import FIXED_LABEL, RANDOM_LABEL

import h5py
import numpy as np
from scipy.io import loadmat

from .structure_utils import (
    write_mat_target_extras,
    write_universal_groups,
)

logger = logging.getLogger(__name__)

class MatToH5Converter:
    """Converts MATLAB .mat files to structured HDF5 format for SCA trace analysis."""
    
    def __init__(self):
        self.format_version = "1.0"
    
    def convert(self, mat_file_path: str, h5_file_path: str, ui_config: Optional[Dict[str, Any]] = None):
        """
        Convert a .mat file to structured .h5 format.
        
        Args:
            mat_file_path: Path to input .mat file
            h5_file_path: Path to output .h5 file
            config: Optional configuration dictionary with field mappings and metadata
        """
        # Load MATLAB file
        logger.info(f"Loading MATLAB file: {mat_file_path}")
        mat_data = loadmat(mat_file_path)
        
        # Remove MATLAB metadata keys
        mat_keys = [k for k in mat_data.keys() if not k.startswith('__')]
        logger.info(f"Available keys in .mat file: {mat_keys}")
        
        traces, labels = self._extract_traces_and_labels_from_mat_file(mat_data)
        
        # Create HDF5 file with universal schema
        logger.info(f"Creating HDF5 file: {h5_file_path}")
        with h5py.File(h5_file_path, 'w') as h5_file:

            write_universal_groups(
                h5_file,
                traces=traces,
                labels=labels,
                ui_config=ui_config,
            )
        
        logger.info(f"Conversion completed successfully!")

    def _extract_traces_and_labels_from_mat_file(
        self,
        mat_data: Dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract traces + labels from a .mat file using simple, predictable rules:
          1) If `field_mappings.traces` exists -> use it.
          2) Else, if fixed/random trace fields exist -> combine and build labels.
          3) Labels are required by schema; if missing, we write zeros + warning.
        """

        mat_keys = [k for k in mat_data.keys() if not k.startswith("__")]
        fixed_field = self._detect_field_name(mat_keys, ["traces_fixed", "fixed_traces", "fixed", "traces_fix"])
        random_field = self._detect_field_name(mat_keys, ["traces_rand", "traces_random", "random_traces", "random", "traces_rnd"])
        if not fixed_field or not random_field:
            raise ValueError(
                f"Available keys: {mat_keys}"
            )
        fixed_traces = np.array(mat_data[fixed_field])
        random_traces = np.array(mat_data[random_field])
        if fixed_traces.ndim != 2 or random_traces.ndim != 2:
            raise ValueError("Fixed/random traces must be 2D arrays.")
        if fixed_traces.shape[1] != random_traces.shape[1]:
            raise ValueError(
                f"Trace length mismatch: fixed={fixed_traces.shape[1]}, random={random_traces.shape[1]}"
            )
        traces = np.vstack([fixed_traces, random_traces])
        fixed_label = FIXED_LABEL
        random_label = RANDOM_LABEL
        labels = np.hstack([
            np.full(fixed_traces.shape[0], fixed_label, dtype=np.uint8),
            np.full(random_traces.shape[0], random_label, dtype=np.uint8),
        ])
        return traces, labels

    def _detect_field_name(self, available_keys: list, possible_names: list) -> Optional[str]:
        """Detect field name from a list of possible variations."""
        for name in possible_names:
            if name in available_keys:
                return name
        return None
    
