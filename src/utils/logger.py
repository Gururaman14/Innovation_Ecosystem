"""
Centralized logging utility for the Innovation Ecosystem Analytics platform.
Provides standardized logging configuration across dashboard, pipeline, and models.
"""

from typing import Optional, Union
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
DEFAULT_LOG_DIR = Path("logs")
DEFAULT_LOG_FILE = DEFAULT_LOG_DIR / "app.log"
DEFAULT_MAX_BYTES = 5 * 1024 * 1024  # 5 MB
DEFAULT_BACKUP_COUNT = 3

_APP_HANDLER_TAG = "_is_app_logger_handler"


def _is_logging_configured(target_logger: Optional[logging.Logger] = None) -> bool:
    """Check whether application handlers have already been attached."""
    target = target_logger or logging.getLogger()
    return any(getattr(handler, _APP_HANDLER_TAG, False) for handler in target.handlers)


def clear_logging_handlers(target_logger: Optional[logging.Logger] = None) -> None:
    """
    Close and detach all application-created handlers.
    Ensures safe resource release during tests and reconfigurations.
    """
    target = target_logger or logging.getLogger()
    for handler in list(target.handlers):
        if getattr(handler, _APP_HANDLER_TAG, False):
            try:
                handler.flush()
                handler.close()
            except Exception:
                pass
            target.removeHandler(handler)


def setup_logging(
    log_file: Optional[Union[str, Path]] = None,
    level: int = logging.INFO,
    max_bytes: int = DEFAULT_MAX_BYTES,
    backup_count: int = DEFAULT_BACKUP_COUNT,
    enable_console: bool = True,
    force: bool = False,
    target_logger: Optional[logging.Logger] = None,
) -> logging.Logger:
    """
    Configure standard logging with rotating file and console handlers.

    Parameters
    ----------
    log_file : Optional[Union[str, Path]]
        Destination path for log file. Defaults to 'logs/app.log'.
    level : int
        Logging threshold level (default: logging.INFO).
    max_bytes : int
        Maximum size per log file before rotation (default: 5 MB).
    backup_count : int
        Number of rotated backup files to retain (default: 3).
    enable_console : bool
        Whether to attach a stream handler writing to stdout (default: True).
    force : bool
        If True, reconfigures handlers even if already initialized.
    target_logger : Optional[logging.Logger]
        Logger instance to configure. Defaults to the root logger.

    Returns
    -------
    logging.Logger
        Configured logger instance.
    """
    target = target_logger or logging.getLogger()

    # Avoid duplicate handlers if already configured
    if not force and _is_logging_configured(target):
        return target

    # If force reconfiguration is requested, clean up existing app handlers first
    if force:
        clear_logging_handlers(target)

    target.setLevel(level)
    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    # 1. Console Handler
    if enable_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        setattr(console_handler, _APP_HANDLER_TAG, True)
        target.addHandler(console_handler)

    # 2. Rotating File Handler
    target_path = Path(log_file) if log_file is not None else DEFAULT_LOG_FILE
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            target_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        setattr(file_handler, _APP_HANDLER_TAG, True)
        target.addHandler(file_handler)
    except Exception as exc:
        # If file logging cannot be initialized, warn via stderr without crashing the app
        sys.stderr.write(f"Warning: Failed to initialize file logger at '{target_path}': {exc}\n")

    # Mute noisy third-party loggers to avoid cluttering operational logs
    noisy_libraries = ("streamlit", "watchdog", "tornado", "urllib3", "matplotlib", "PIL")
    for lib in noisy_libraries:
        logging.getLogger(lib).setLevel(logging.WARNING)

    return target


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    Retrieve or create a logger instance, ensuring logging is configured.

    Parameters
    ----------
    name : Optional[str]
        Logger hierarchy name (e.g., 'dashboard', 'pipeline', 'econometrics').

    Returns
    -------
    logging.Logger
    """
    if not _is_logging_configured():
        setup_logging()
    return logging.getLogger(name or "innovation_ecosystem")
