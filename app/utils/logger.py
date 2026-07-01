import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


LOG_PATH = Path("data/logs/workflow.log")
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
    )
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not any(getattr(handler, "_workflow_file_handler", False) for handler in logger.handlers):
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            LOG_PATH,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
        file_handler._workflow_file_handler = True
        logger.addHandler(file_handler)
    return logger
