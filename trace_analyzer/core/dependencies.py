"""
Dependency management for trace_analyzer package.
"""

import importlib
from typing import Dict, Any
from trace_analyzer.core.logging_utils import setup_logger

# Configure logging
logger = setup_logger(__name__)

# Define required dependencies by component
DEPENDENCIES = {
    'base': ['os', 'sys', 'numpy', 'pandas', 'json', 'logging', 'datetime'],
    'scipy': ['scipy.io', 'scipy.interpolate', 'scipy.signal', 'scipy.stats'],
    'sklearn': ['sklearn.svm', 'sklearn.neural_network', 'sklearn.model_selection', 
                'sklearn.preprocessing', 'sklearn.ensemble', 'sklearn.metrics', 'sklearn.decomposition'],
    'interactive': ['ipywidgets', 'ipyfilechooser', 'matplotlib.pyplot', 'IPython.display', 'PIL'],
}

class DependencyManager:
    """Singleton for managing package dependencies"""
    _instance = None
    _status = {}
    _modules = {}
    
    def __new__(cls):
        if cls._instance is None:
            # logger.info("Initializing dependency manager...")
            cls._instance = super(DependencyManager, cls).__new__(cls)
            cls._instance._initialize()
        return cls._instance
    
    def _initialize(self):
        """Initialize the dependency manager by checking all dependencies"""
        self._status = {}
        self._modules = {}
        self._check_dependencies()
        self._log_status_summary()
    
    def _check_dependencies(self):
        """Check all dependencies and store their status"""
        for category, modules in DEPENDENCIES.items():
            self._status[category] = True
            
            for module_name in modules:
                try:
                    module = importlib.import_module(module_name)
                    self._modules[module_name] = module
                except ImportError as e:
                    logger.warning(f"Module {module_name} not available: {str(e)}")
                    self._status[category] = False
    
    def _log_status_summary(self):
        """Log a summary of dependency status"""
        # logger.info("=== Dependency Status Summary ===")
        all_good = True
        
        for category, status in self._status.items():
            if  not status:
                all_good = False
        
        # if all_good:
        #     logger.info("All dependencies successfully imported!")
        # else:
        #     logger.warning("Some dependencies are missing - functionality may be limited")
    
    def get_status(self) -> Dict[str, bool]:
        """Get the status of all dependency categories"""
        return self._status.copy()
    
    def get_module(self, name: str) -> Any:
        """Get a specific module if it's available"""
        return self._modules.get(name)
    
    def check_category(self, category: str) -> bool:
        """Check if all dependencies in a category are available"""
        return self._status.get(category, False)

# Create a singleton instance to be imported elsewhere
dependency_manager = DependencyManager()

# This will be run when the module is imported
# if __name__ != "__main__":
    # logger.info("Dependency manager initialized and ready") 