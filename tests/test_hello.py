"""Basic tests to verify the project structure."""
import pytest


def test_imports():
    """Test that core modules can be imported."""
    from mlprojects import __version__
    assert __version__ == "1.0.0"


def test_config_exists():
    """Test that config module can be imported."""
    from mlprojects.config import ConfigurationManager
    assert ConfigurationManager is not None


def test_logger_exists():
    """Test that logger module exists."""
    from mlprojects import logger
    assert logger is not None
