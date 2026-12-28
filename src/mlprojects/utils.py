import os
import sys
import yaml
import json
import pickle
import logging
from pathlib import Path
from typing import Any, Dict, List, Union

from mlprojects.exception import CustomException

try:
    from box import ConfigBox
except ImportError:  # pragma: no cover - fallback when python-box isn't installed

    class ConfigBox(dict):
        """Minimal ConfigBox fallback: dot-accessible dict."""

        def __getattr__(self, key: str) -> Any:
            try:
                return self[key]
            except KeyError:
                raise AttributeError(f"'ConfigBox' object has no attribute '{key}'")

        def __setattr__(self, key: str, value: Any) -> None:
            self[key] = value


def read_yaml(filepath: str) -> ConfigBox:
    """
    Read YAML file and return as ConfigBox (dot-accessible dict).
    """
    try:
        with open(filepath, "r") as f:
            content = yaml.safe_load(f)
        logging.info(f"YAML file loaded: {filepath}")
        return ConfigBox(content or {})
    except Exception as e:
        raise CustomException(e, sys)


def write_yaml(filepath: str, data: Dict, replace: bool = False):
    """
    Write data to YAML file.
    """
    try:
        if replace and os.path.exists(filepath):
            os.remove(filepath)

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w") as f:
            yaml.dump(data, f, default_flow_style=False)
        logging.info(f"YAML file saved: {filepath}")
    except Exception as e:
        raise CustomException(e, sys)


def save_object(filepath: str, obj: Any):
    """
    Save Python object using pickle.
    """
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump(obj, f)
        logging.info(f"Object saved: {filepath}")
    except Exception as e:
        raise CustomException(e, sys)


def load_object(filepath: str) -> Any:
    """
    Load Python object from pickle file.
    """
    try:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")

        with open(filepath, "rb") as f:
            obj = pickle.load(f)
        logging.info(f"Object loaded: {filepath}")
        return obj
    except Exception as e:
        raise CustomException(e, sys)


def save_json(filepath: str, data: Dict, indent: int = 2):
    """
    Save data as JSON file.
    """
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(data, f, indent=indent, default=str)
        logging.info(f"JSON saved: {filepath}")
    except Exception as e:
        raise CustomException(e, sys)


def load_json(filepath: str) -> Dict:
    """
    Load data from JSON file.
    """
    try:
        with open(filepath, "r") as f:
            data = json.load(f)
        logging.info(f"JSON loaded: {filepath}")
        return data
    except Exception as e:
        raise CustomException(e, sys)


def create_directories(dir_paths: List[Union[str, Path]], exist_ok: bool = True):
    """
    Create multiple directories.
    """
    for path in dir_paths:
        os.makedirs(path, exist_ok=exist_ok)
        logging.info(f"Directory created: {path}")


def get_file_size(filepath: str) -> str:
    """
    Get human-readable file size.
    """
    size = os.path.getsize(filepath)
    for unit in ["B", "KB", "MB", "GB"]:
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} TB"


def get_model_size(model_path: str) -> Dict[str, Any]:
    """
    Get model file size and basic info.
    """
    if not os.path.exists(model_path):
        return {"exists": False}

    size_bytes = os.path.getsize(model_path)
    return {
        "exists": True,
        "size_bytes": size_bytes,
        "size_human": get_file_size(model_path),
        "path": model_path
    }


def setup_logging(log_level: str = "INFO", log_file: str = None):
    """
    Configure application logging.
    """
    level = getattr(logging, log_level.upper(), logging.INFO)

    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers
    )


# Add ConfigBox import if not available
try:
    from box import ConfigBox
except ImportError:
    # Fallback if python-box not installed
    class ConfigBox(dict):
        def __getattr__(self, key):
            try:
                return self[key]
            except KeyError:
                raise AttributeError(f"'ConfigBox' object has no attribute '{key}'")

        def __setattr__(self, key, value):
            self[key] = value
