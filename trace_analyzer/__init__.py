"""
Trace Analyzer package initialization
"""

from trace_analyzer.core.logging_utils import setup_logger

# Configure package logging
logger = setup_logger(__name__)

# Try to import new refactored modules
try:
    from .core.dependencies import dependency_manager
    # logger.info("Trace Analyzer package initialized with dependency management")
    # logger.info("Dependency status: " + 
    #            ("All dependencies OK" if all(dependency_manager.get_status().values()) else 
                # "Some dependencies are missing"))
except ImportError as e:
    logger.warning(f"Running in compatibility mode: {e}")