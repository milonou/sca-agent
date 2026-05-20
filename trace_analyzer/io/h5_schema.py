from __future__ import annotations

import json
import os
from typing import Any, Dict

from trace_analyzer.core.config import PATHS
from trace_analyzer.utils.path_utils import resolve_file_path
from trace_analyzer.core.logging_utils import setup_logger

logger = setup_logger(__name__)

def _read_json_file(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_h5_schema_template_from_package() -> Dict[str, Any]:
    config_path = PATHS.get("H5_SCHEMA_TEMPLATE", "")
    if config_path:
        try:
            logger.info(f"Loading H5 schema template from: {resolve_file_path(config_path)}")
            return _read_json_file(resolve_file_path(config_path))
        except FileNotFoundError:
            pass

    try:
        from importlib import resources  # type: ignore

        data = (
            resources.files("trace_analyzer.utils.converters.h5_templates")
            / "sca_universal_format_v1.json"
        ).read_text(encoding="utf-8")
        return json.loads(data)
    except Exception:
        pass

    pkg_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    candidate = os.path.join(
        pkg_root,
        "utils",
        "converters",
        "h5_templates",
        "sca_universal_format_v1.json",
    )
    if os.path.exists(candidate):
        return _read_json_file(candidate)

    raise FileNotFoundError(
        "Could not locate sca_universal_format_v1.json. "
        "Install package data or set PATHS['H5_SCHEMA_TEMPLATE']."
    )

