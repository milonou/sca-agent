"""
Base class for trace analyzer attacks.
"""

from trace_analyzer.core.logging_utils import setup_logger
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple
from trace_analyzer.ui.progress_wrapper import ProgressWrapper
from trace_analyzer.utils.file_utils import load_h5_traces

logger = setup_logger(__name__)

class BaseAttack(ABC):
    """Abstract base class for all attack types"""
    
    def __init__(self, config=None):
        """Initialize the attack with configuration"""
        self.config = config
        attack_type = config.get('type') if config else 'unknown'
        if not hasattr(self, "attack_label") or not getattr(self, "attack_label", None):
            self.attack_label = str(attack_type) if attack_type else "Attack"
        logger.info(f"Initialized {attack_type} attack")
    
    @abstractmethod
    def execute(self):
        """Execute the attack and return results"""
        pass
    
    def get_settings(self):
        """Get attack-specific settings from config"""
        if not self.config:
            return {}
        attack_settings = self.config.get('attack_settings', {})
        target_settings = self.config.get('target_settings', {})
        logger.info(f"Attack settings: {attack_settings}")
        logger.info(f"Target settings: {target_settings}")
        
        return attack_settings, target_settings

    # Shared helpers
    def map_severity(self, score: float) -> str:
        """Map a numeric score (e.g., accuracy, effect size) into a severity level."""
        try:
            value = float(score)
        except Exception:
            value = 0.0
        if value > 0.75:
            return "high"
        if value > 0.5:
            return "medium"
        return "low"

    def _prepare_progress(self) -> ProgressWrapper:
        """Prepare and return a ProgressWrapper for the attack."""
        try:
            from trace_analyzer.ui.progress_display import AttackProgressDisplay
            display = AttackProgressDisplay(getattr(self, 'attack_label', 'Attack'))
            display.start_attack()
            return ProgressWrapper(display)
        except Exception:
            logger.debug("Progress display not available or failed to initialize")
            return ProgressWrapper(None)


    def _load_h5_traces(
        self,
        trace_file: str,
        *,
        require_labels: bool = True,
        progress: Optional[ProgressWrapper] = None,
    ):
        """Load traces (+ optional labels) and metadata from a universal-schema H5 trace file.

        Expected schema:
        - capture/traces
        - target/labels (optional depending on require_labels)
        - target/plaintexts/value (optional)
        - target/ciphertexts/value (optional)
        - target/keys/raw_key/value (optional)

        Returns:
            (traces, labels_or_none, metadata_dict)
        """
        try:
            return load_h5_traces(trace_file, require_labels=require_labels)
        except Exception as e:
            if progress:
                progress.attack_failed(str(e))
            raise

    @staticmethod
    def _split_fixed_random_groups(traces, labels, fixed_label, random_label):
        """Split traces into fixed/random groups by label values."""
        group_fixed = traces[labels == fixed_label]
        group_random = traces[labels == random_label]
        if group_fixed.size == 0 or group_random.size == 0:
            raise ValueError(
                f"H5 file must contain both fixed (label={fixed_label}) and "
                f"random (label={random_label}) traces."
            )
        return group_fixed, group_random

class GenericAttack(BaseAttack):
    """Generic side-channel attack"""
    
    def execute(self):
        """Execute a generic side-channel attack"""
        logger.info(f"Executing generic side-channel attack...")
        
        attack_settings, target_settings = self.get_settings()
        return self.generic_attack(attack_settings, target_settings)
    
    def generic_attack(self, attack_settings, target_settings):
        """Generic attack implementation"""
        raise NotImplementedError("Generic attack not implemented in base class")
