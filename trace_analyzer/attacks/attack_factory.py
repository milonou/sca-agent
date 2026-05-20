"""
Factory for creating attack instances.
"""

from trace_analyzer.core.logging_utils import setup_logger
from trace_analyzer.attacks.registry import ATTACK_CLASS_REGISTRY

logger = setup_logger(__name__)

def create_attack(config):
    """Create an attack instance based on the configuration."""
    if not config:
        raise ValueError("Configuration is required to create an attack")

    attack_type = config.get('type')
    if not attack_type:
        raise ValueError("Attack type is required in configuration")

    attack_class = ATTACK_CLASS_REGISTRY.get(attack_type)
    if not attack_class:
        raise ValueError(f"Unknown attack type: {attack_type}")

    return attack_class(config) 