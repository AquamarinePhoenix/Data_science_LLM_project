from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from raglib import config

RUN_LOG_NAME = "run_log.txt"
RECORDS_LOG_NAME = "qa_log.jsonl"
LOG_LINE_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
FILE_NAME_TIME_FORMAT = "%Y%m%d_%H%M%S"


def create_run_id() -> str:
    return str(uuid4())


def timestamp_now() -> str:
    """Local time with its UTC offset, for example 2026-11-03T10:15:00+02:00."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def make_logs_folder(logs_dir: Path | None = None) -> Path:
    """Create the logs folder only when it is needed, not at import time."""
    if logs_dir is None:
        logs_dir = config.LOGS_DIR
    logs_dir.mkdir(parents=True, exist_ok=True)
    return logs_dir


def write_to_log(text: str, run_id: str | None = None) -> None:
    timestamp = datetime.now().strftime(LOG_LINE_TIME_FORMAT)
    if run_id:
        message = f"[{timestamp}] [RUN: {run_id}] {text}"
    else:
        message = f"[{timestamp}] {text}"

    print(message)
    with (make_logs_folder() / RUN_LOG_NAME).open("a", encoding="utf-8") as file:
        file.write(f"{message}\n")


def append_record(record: dict, logs_dir: Path | None = None) -> None:
    """Add one JSON object as one line of qa_log.jsonl."""
    log_file = make_logs_folder(logs_dir) / RECORDS_LOG_NAME
    with log_file.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_results(name: str, data: dict, logs_dir: Path | None = None) -> Path:
    """Write <name>_<timestamp>.json and return the path."""
    timestamp = datetime.now().strftime(FILE_NAME_TIME_FORMAT)
    path = make_logs_folder(logs_dir) / f"{name}_{timestamp}.json"
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
    return path
