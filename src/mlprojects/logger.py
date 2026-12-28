import logging
import os
import sys
from datetime import UTC
from typing import Any

# Default log format
DEFAULT_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
DETAILED_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(funcName)s() - %(message)s"


def setup_logging(
    log_level: str = "INFO",
    log_file: str | None = None,
    detailed: bool = False,
    json_format: bool = False,
) -> logging.Logger:
    """
    Configure application-wide logging.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional path to log file
        detailed: Include filename, line number, function name
        json_format: Output as JSON for log aggregation

    Returns:
        Root logger
    """
    level = getattr(logging, log_level.upper(), logging.INFO)
    fmt = DETAILED_FORMAT if detailed else DEFAULT_FORMAT

    # Clear existing handlers
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(level)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)

    if json_format:
        console_handler.setFormatter(JsonFormatter())
    else:
        console_handler.setFormatter(logging.Formatter(fmt))

    root_logger.addHandler(console_handler)

    # File handler
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)

        if json_format:
            file_handler.setFormatter(JsonFormatter())
        else:
            file_handler.setFormatter(logging.Formatter(DETAILED_FORMAT))

        root_logger.addHandler(file_handler)

    # Suppress noisy loggers
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("mlflow").setLevel(logging.WARNING)

    return root_logger


class JsonFormatter(logging.Formatter):
    """JSON log formatter for structured logging."""

    def format(self, record: logging.LogRecord) -> str:
        import json
        from datetime import datetime

        log_obj = {
            "timestamp": datetime.now(tz=UTC).isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        # Add extra fields
        if hasattr(record, "extra"):
            log_obj.update(record.extra)

        # Add exception info
        if record.exc_info:
            log_obj["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_obj)


def get_logger(name: str) -> logging.Logger:
    """
    Get logger instance for module.

    Args:
        name: Logger name (usually __name__)

    Returns:
        Logger instance
    """
    return logging.getLogger(name)


# Initialize default logging
setup_logging(log_level=os.getenv("LOG_LEVEL", "INFO"))


# Convenience functions for structured logging
def log_metric(
    logger: logging.Logger,
    metric_name: str,
    value: float,
    step: int | None = None,
    **tags,
):
    """Log a metric with optional step and tags."""
    extra = {"metric": metric_name, "value": value}
    if step is not None:
        extra["step"] = step
    extra.update(tags)
    logger.info(f"Metric: {metric_name}={value}", extra={"extra": extra})


def log_param(logger: logging.Logger, param_name: str, value: Any, **tags):
    """Log a parameter."""
    extra = {"param": param_name, "value": value}
    extra.update(tags)
    logger.info(f"Param: {param_name}={value}", extra={"extra": extra})


def log_artifact(
    logger: logging.Logger, artifact_path: str, artifact_type: str = "file", **tags
):
    """Log an artifact reference."""
    extra = {"artifact_path": artifact_path, "artifact_type": artifact_type}
    extra.update(tags)
    logger.info(f"Artifact: {artifact_path}", extra={"extra": extra})


# Context manager for timed operations
class TimedOperation:
    """Context manager for timing and logging operations."""

    def __init__(
        self, logger: logging.Logger, operation_name: str, level: int = logging.INFO
    ):
        self.logger = logger
        self.operation_name = operation_name
        self.level = level
        self.start_time = None

    def __enter__(self):
        import time

        self.start_time = time.time()
        self.logger.log(self.level, f"Starting: {self.operation_name}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        import time

        elapsed = time.time() - self.start_time
        if exc_type is None:
            self.logger.log(
                self.level, f"Completed: {self.operation_name} (took {elapsed:.2f}s)"
            )
        else:
            self.logger.error(
                f"Failed: {self.operation_name} after {elapsed:.2f}s - {exc_val}"
            )
        return False


# Initialize module logger
logger = get_logger(__name__)
