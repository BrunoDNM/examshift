"""Structured logging utility for ExamShift."""

import logging
import sys
from typing import Optional


def get_logger(name: str = "examshift", level: Optional[int] = logging.INFO) -> logging.Logger:
    """Returns a configured logger with clean formatted output."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level or logging.INFO)
        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False
    return logger
