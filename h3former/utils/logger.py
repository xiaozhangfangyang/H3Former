"""Small logging helper."""

import logging


def get_logger(name: str = "h3former") -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    return logging.getLogger(name)
