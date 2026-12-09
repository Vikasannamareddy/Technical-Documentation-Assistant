
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from app.core.config import get_settings
_logging_configured = False
def setup_logging():
    global _logging_configured
    if _logging_configured:
        return
    settings = get_settings()
    # Create logs directory if it does not exist
    log_directory = Path("logs")
    log_directory.mkdir(parents=True, exist_ok=True)
    # Configure root logger
    root_logger = logging.getLogger()
    log_level = logging.DEBUG if settings.DEBUG else logging.INFO
    root_logger.setLevel(log_level)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    # File handler with automatic rotation
    file_handler = RotatingFileHandler(
        filename=log_directory / "app.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8"
    )

    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    _logging_configured = True


def get_logger(name: str):
    return logging.getLogger(name)
