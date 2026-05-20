import logging
import sys
from .config import LOGGING

def setup_logger(name, output_stream=None):
    """Set up a logger with the specified name and configuration."""
    logger = logging.getLogger(name)
    
    # Only add handlers if they haven't been added yet AND the logger doesn't have parents with handlers
    if not logger.handlers and all(not parent.handlers for parent in _get_parent_loggers(logger)):
        # Create console handler
        stream = output_stream or sys.stderr
        console_handler = logging.StreamHandler(stream)
        console_handler.setFormatter(logging.Formatter(LOGGING['FORMAT']))
        
        # Set level and add handler
        logger.setLevel(LOGGING['LEVEL'])
        logger.addHandler(console_handler)
        
        # Prevent propagation to prevent duplicate logs
        logger.propagate = False
    
    return logger

def _get_parent_loggers(logger):
    """Get all parent loggers of the given logger."""
    parent_loggers = []
    name_parts = logger.name.split('.')
    
    # Build parent logger names and get the loggers
    for i in range(1, len(name_parts)):
        parent_name = '.'.join(name_parts[:-i])
        if parent_name:
            parent_loggers.append(logging.getLogger(parent_name))
    
    # Add the root logger
    parent_loggers.append(logging.getLogger())
    
    return parent_loggers 