from typing import Any, Optional
import logging

logger = logging.getLogger(__name__)


class ProgressWrapper:
    """No-op progress wrapper for headless (non-Jupyter) execution."""

    def __init__(self, display: Optional[Any]):
        self._display = display

    def _call(self, method: str, *args, **kwargs):
        if self._display:
            try:
                getattr(self._display, method)(*args, **kwargs)
            except Exception:
                logger.debug("ProgressWrapper.%s failed silently", method)

    def start_attack(self):              self._call("start_attack")
    def start_training(self):            self._call("start_training")
    def loading_model(self, path: str):  self._call("loading_model", path)
    def model_evaluation(self):          self._call("model_evaluation")

    def attack_completed(self, accuracy: float, severity: str):
        self._call("attack_completed", accuracy, severity)

    def attack_completed_leakage(self, leakage_detected: bool, severity: str):
        self._call("attack_completed_leakage", leakage_detected, severity)

    def attack_failed(self, reason: str):
        self._call("attack_failed", reason)
