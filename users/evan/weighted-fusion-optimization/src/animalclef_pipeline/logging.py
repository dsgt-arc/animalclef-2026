from __future__ import annotations

import logging
import sys

LOGGER_NAME = "animalclef"


def _configure_default_logger() -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers:
        return logger

    handler = logging.StreamHandler(stream=sys.stdout)
    formatter = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    handler.setFormatter(formatter)

    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def get_logger() -> logging.Logger:
    return _configure_default_logger()


def log(message: str) -> None:
    get_logger().info(message)


__all__ = ["LOGGER_NAME", "get_logger", "log"]
