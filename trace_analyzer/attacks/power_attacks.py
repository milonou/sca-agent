"""
Power analysis attack implementations.
"""

from trace_analyzer.core.logging_utils import setup_logger
from .base_attack import BaseAttack
import numpy as np
from trace_analyzer.attacks.attack_result import AttackResult
from trace_analyzer.utils.file_utils import get_path_or_fail

logger = setup_logger(__name__)

class PowerAttack(BaseAttack):
    """Base class for power analysis attacks"""
    
    def __init__(self, config=None):
        super().__init__(config)
    
    def _get_attack_settings(self, attack_settings: dict, settings_key: str) -> dict:
        """Get attack-specific settings with fallback to empty dict."""
        return attack_settings.get(settings_key, {})

class SPAAttack(PowerAttack):
    """Simple Power Analysis attack"""
    
    def __init__(self, config=None):
        super().__init__(config)
        self.attack_type = "SCA-POWER-SPA"
        self.attack_label = "SPA"
    
    def execute(self):
        logger.info("Executing SPA attack")
        attack_settings, target_settings = self.get_settings()
        return self._spa_attack(attack_settings, target_settings)

    def _spa_attack(self, attack_settings, target_settings):
        """Perform a Simple Power Analysis attack."""
        logger.info("Performing SPA attack...")
        
        progress = self._prepare_progress()
        
        # Load H5 trace data
        try:
            trace_file = get_path_or_fail(target_settings, "trace_file", "Trace file")
        except Exception as e:
            progress.attack_failed(str(e))
            raise
        all_traces, labels, metadata_dict = self._load_h5_traces(trace_file, require_labels=True, progress=progress)
        
        # Use fixed traces for SPA analysis
        fixed_label = metadata_dict['fixed_label']
        traces_fixed = all_traces[labels == fixed_label]
        
        if traces_fixed.shape[0] == 0:
            progress.attack_failed("No fixed traces in H5")
            raise ValueError(f"H5 file must contain fixed traces (label={fixed_label}) for SPA.")

        logger.info(f"Fixed traces shape: {traces_fixed.shape}")
        
        # Perform SPA analysis
        mean_trace = np.mean(traces_fixed, axis=0)
        
        spa_settings = self._get_attack_settings(attack_settings, 'sca-power-spa_settings')
        std_dev_threshold = spa_settings.get('std_dev_threshold', 3.0)
        
        mean_of_mean = np.mean(mean_trace)
        std_of_mean = np.std(mean_trace)
        upper_bound = mean_of_mean + std_dev_threshold * std_of_mean
        points_of_interest = np.where(mean_trace > upper_bound)[0]
        
        leakage_detected = len(points_of_interest) > 0
        logger.info(f"Found {len(points_of_interest)} points of interest.")

        severity = "high" if leakage_detected else "low"
        metrics = [
            {"type": "points_of_interest_count", "value": int(len(points_of_interest))},
            {"type": "std_dev_threshold", "value": float(std_dev_threshold)}
        ]
        extra = {
            "points_of_interest": points_of_interest.tolist(),
        }
        progress.attack_completed_leakage(bool(leakage_detected), severity)
        return AttackResult(
            severity_level=severity,
            leakage_detected=bool(leakage_detected),
            metrics=metrics,
            extra=extra,
        ).to_dict()

class CPAAttack(PowerAttack):
    """Correlation Power Analysis attack"""
    
    def __init__(self, config=None):
        super().__init__(config)
        self.attack_type = "SCA-POWER-CPA"
        self.attack_label = "CPA"
    
    def execute(self):
        logger.info("Executing CPA attack")
        attack_settings, target_settings = self.get_settings()
        return self._cpa_attack(attack_settings, target_settings)

    def _cpa_attack(self, attack_settings, target_settings):
        """Perform a Correlation Power Analysis attack."""
        logger.info("Performing CPA attack...")
        
        progress = self._prepare_progress()
        
        # Load H5 trace data
        try:
            trace_file = get_path_or_fail(target_settings, "trace_file", "Trace file")
        except Exception as e:
            progress.attack_failed(str(e))
            raise
        # Labels are optional for CPA if plaintexts are present.
        all_traces, labels, metadata_dict = self._load_h5_traces(trace_file, require_labels=False, progress=progress)
        
        # Prepare hypothesis vector for CPA
        if 'plaintexts' in metadata_dict:
            plaintexts = metadata_dict['plaintexts']
            hypothesis_vector = plaintexts.flatten() if len(plaintexts.shape) > 1 else plaintexts
        else:
            logger.warning("No plaintexts found in H5 file, using labels as hypothesis")
            if labels is None:
                msg = "CPA requires either plaintexts or labels in the H5 file (universal: target/plaintexts/value or target/labels)."
                progress.attack_failed(msg)
                raise ValueError(msg)
            hypothesis_vector = labels.astype(float)
        
        # Use all traces for CPA analysis
        traces = all_traces
        
        if traces.shape[0] != len(hypothesis_vector):
            progress.attack_failed("Traces and hypothesis length mismatch")
            raise ValueError("Number of traces must match the length of the hypothesis vector.")

        logger.info(f"Traces shape: {traces.shape}, Hypothesis vector length: {len(hypothesis_vector)}")

        # Calculate Pearson correlation for each time sample
        mean_traces = np.mean(traces, axis=1)
        mean_hypothesis = np.mean(hypothesis_vector)
        
        numerator = np.sum((traces - mean_traces[:, np.newaxis]) * (hypothesis_vector - mean_hypothesis)[:, np.newaxis], axis=0)
        denominator = np.sqrt(np.sum((traces - mean_traces[:, np.newaxis])**2, axis=0) * np.sum((hypothesis_vector - mean_hypothesis)**2))
        
        correlations = numerator / denominator
        max_correlation = np.max(np.abs(correlations))
        
        cpa_settings = self._get_attack_settings(attack_settings, 'sca-power-cpa_settings')
        threshold = cpa_settings.get('correlation_threshold', 0.4)
        
        leakage_detected = max_correlation > threshold
        logger.info(f"Max absolute correlation found: {max_correlation:.4f}")

        severity = "high" if leakage_detected else "low"
        metrics = [
            {"type": "max_correlation", "value": float(max_correlation)},
            {"type": "correlation_threshold", "value": float(threshold)}
        ]
        progress.attack_completed_leakage(bool(leakage_detected), severity)
        return AttackResult(
            severity_level=severity,
            leakage_detected=bool(leakage_detected),
            metrics=metrics,
        ).to_dict()

class DPAAttack(PowerAttack):
    """Differential Power Analysis attack"""
    
    def __init__(self, config=None):
        super().__init__(config)
        self.attack_type = "SCA-POWER-DPA"
        self.attack_label = "DPA"
    
    def execute(self):
        logger.info("Executing DPA attack")
        attack_settings, target_settings = self.get_settings()
        return self._dpa_attack(attack_settings, target_settings)

    def _dpa_attack(self, attack_settings, target_settings):
        """Perform a Differential Power Analysis attack."""
        logger.info("Performing DPA attack...")

        progress = self._prepare_progress()

        # Load H5 trace data
        try:
            trace_file = get_path_or_fail(target_settings, "trace_file", "Trace file")
        except Exception as e:
            progress.attack_failed(str(e))
            raise
        all_traces, labels, metadata_dict = self._load_h5_traces(trace_file, require_labels=True, progress=progress)
        
        # Split traces based on labels for DPA analysis
        fixed_label = metadata_dict['fixed_label']
        random_label = metadata_dict['random_label']
        group1_traces = all_traces[labels == fixed_label]
        group2_traces = all_traces[labels == random_label]

        if group1_traces.shape[0] == 0:
            logger.warning(f"No fixed traces found in the H5 file (label={fixed_label}).")
        if group2_traces.shape[0] == 0:
            logger.warning(f"No random traces found in the H5 file (label={random_label}).")
        if group1_traces.shape[0] == 0 or group2_traces.shape[0] == 0:
            progress.attack_failed("Missing fixed/random groups in H5")
            raise ValueError(f"H5 file must contain both fixed (label={fixed_label}) and random (label={random_label}) traces for DPA.")

        logger.info(f"Group 1 traces shape: {group1_traces.shape}, Group 2 traces shape: {group2_traces.shape}")
        
        # Calculate the difference of means
        mean_group1 = np.mean(group1_traces, axis=0)
        mean_group2 = np.mean(group2_traces, axis=0)
        difference_trace = np.abs(mean_group1 - mean_group2)
        
        max_difference = np.max(difference_trace)
        
        dpa_settings = self._get_attack_settings(attack_settings, 'sca-power-dpa_settings')
        threshold = dpa_settings.get('difference_threshold', 0.1)
        
        leakage_detected = max_difference > threshold
        logger.info(f"Maximum difference of means found: {max_difference:.4f}")

        severity = "high" if leakage_detected else "low"
        metrics = [
            {"type": "max_difference", "value": float(max_difference)},
            {"type": "difference_threshold", "value": float(threshold)}
        ]
        progress.attack_completed_leakage(bool(leakage_detected), severity)
        return AttackResult(
            severity_level=severity,
            leakage_detected=bool(leakage_detected),
            metrics=metrics,
        ).to_dict()