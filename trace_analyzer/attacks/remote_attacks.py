"""
Remote side-channel attack implementations.
"""

from trace_analyzer.core.logging_utils import setup_logger
from trace_analyzer.attacks.base_attack import BaseAttack


logger = setup_logger(__name__)

class RemoteAttack(BaseAttack):
    """Implementation of remote side-channel attack"""
    
    def execute(self):
        """Execute the remote side-channel attack"""
        logger.info("Executing remote side-channel attack")
        attack_settings, target_settings = self.get_settings()
        
        return self.remote_attack(attack_settings, target_settings)
    
    def remote_attack(self, attack_settings, target_settings):
        """Implement the remote attack"""
        logger.info("Remote attack invoked")

        progress = self._prepare_progress()
        message = "Remote attack functionality is to be implemented."

        logger.warning(message)
        progress.attack_failed(message)
        raise NotImplementedError(message)