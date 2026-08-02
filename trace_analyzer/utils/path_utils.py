"""
Utility functions for path resolution and file location.
"""

import os
from trace_analyzer.core.logging_utils import setup_logger

logger = setup_logger(__name__)

def find_project_root():
    """
    Find the project root directory by looking for the 'io' directory.
    
    Returns:
        str: Path to the project root directory
    """
    def _has_expected_io_structure(base_dir: str) -> bool:
        """Return True if base_dir/io looks like the main project io folder."""
        inputs_dir = os.path.join(base_dir, 'io', 'inputs')
        return (
            os.path.isdir(os.path.join(inputs_dir, 'attacks'))
            or os.path.isdir(os.path.join(inputs_dir, 'datasets'))
            or os.path.isdir(os.path.join(inputs_dir, 'features'))
            or os.path.isdir(os.path.join(inputs_dir, 'models'))
        )

    # Start from current working directory.
    current_path = os.getcwd()

    search_path = os.path.abspath(current_path)
    fallback_candidate = None
    while True:
        if os.path.isdir(os.path.join(search_path, 'io')):
            if _has_expected_io_structure(search_path):
                return search_path
            if fallback_candidate is None:
                fallback_candidate = search_path

        parent = os.path.dirname(search_path)
        if parent == search_path:  # filesystem root
            break
        search_path = parent

    if fallback_candidate is not None:
        return fallback_candidate
    
    # If not found, use current working directory as fallback
    logger.warning(f"Could not find project root with 'io' directory. Using current directory: {current_path}")
    return current_path


def get_models_dir(models_subdir: str) -> str:
    """Return the models directory under the detected project root."""
    project_root = os.path.dirname(os.getcwd())
    if not os.path.isdir(os.path.join(project_root, 'io')):
        project_root = os.getcwd()
    models_dir = os.path.join(project_root, models_subdir)
    os.makedirs(models_dir, exist_ok=True)
    return models_dir

def resolve_file_path(file_path, project_root=None):
    """
    Resolve a file path to an absolute path, handling both relative and absolute paths.
    
    Args:
        file_path (str): The file path to resolve
        project_root (str, optional): The project root directory. If None, will be auto-detected.
    
    Returns:
        str: Absolute path to the file
        
    Raises:
        FileNotFoundError: If the file cannot be found
    """
    if not file_path:
        raise ValueError("File path cannot be empty")
    
    # If already absolute and exists, return as-is
    if os.path.isabs(file_path) and os.path.exists(file_path):
        return file_path
    
    # Find project root if not provided
    if project_root is None:
        project_root = find_project_root()
    
    logger.info(f"Resolving file path: {file_path} with project root: {project_root}")
    
    # Handle relative paths
    if not os.path.isabs(file_path):
        # Try relative to project root first
        candidate_path = os.path.join(project_root, file_path)
        if os.path.exists(candidate_path):
            logger.info(f"File found at: {candidate_path}")
            return candidate_path
        
        # Try relative to current working directory
        candidate_path = os.path.abspath(file_path)
        if os.path.exists(candidate_path):
            logger.info(f"File found at: {candidate_path}")
            return candidate_path

        # Bare filenames from the agent often omit the io/inputs/<kind>/ prefix.
        # Search the standard I/O folders so e.g. "ascad_fixedkey_features.csv"
        # resolves to io/inputs/features/ascad_fixedkey_features.csv.
        basename = os.path.basename(file_path)
        for subdir in (
            os.path.join("io", "inputs", "features"),
            os.path.join("io", "inputs", "datasets"),
            os.path.join("io", "inputs", "models"),
            os.path.join("io", "inputs", "attacks"),
            os.path.join("io", "outputs", "reports"),
        ):
            candidate_path = os.path.join(project_root, subdir, basename)
            if os.path.exists(candidate_path):
                logger.info(f"File found at: {candidate_path}")
                return candidate_path
    
    # Handle absolute paths that might have old prefixes
    if os.path.isabs(file_path):
        # Support legacy absolute paths that used a hardcoded '/sca-toolbox' prefix
        normalized = file_path.replace('\\', '/')
        legacy_prefix = '/sca-toolbox'
        if normalized.startswith(legacy_prefix):
            # Remove the legacy prefix and any leading separators
            relative_part = normalized[len(legacy_prefix):].lstrip('/')
            # Reconstruct a platform-correct path under the detected project root
            candidate_path = os.path.join(project_root, *relative_part.split('/'))
            if os.path.exists(candidate_path):
                logger.info(f"File found after legacy prefix conversion: {candidate_path}")
                return candidate_path
    
    # If we get here, the file wasn't found
    raise FileNotFoundError(f"Could not locate file: {file_path}")

def ensure_file_exists(file_path, file_description="File"):
    """
    Ensure a file exists and return its resolved absolute path.
    
    Args:
        file_path (str): The file path to check
        file_description (str): Description of the file for error messages
    
    Returns:
        str: Absolute path to the file
        
    Raises:
        ValueError: If file_path is empty
        FileNotFoundError: If the file cannot be found
    """
    if not file_path:
        raise ValueError(f"{file_description} path cannot be empty")
    
    try:
        resolved_path = resolve_file_path(file_path)
        logger.info(f"{file_description} located at: {resolved_path}")
        return resolved_path
    except FileNotFoundError:
        logger.error(f"{file_description} not found: {file_path}")
        raise FileNotFoundError(f"{file_description} not found: {file_path}") 