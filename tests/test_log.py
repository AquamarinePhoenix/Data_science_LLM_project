from __future__ import annotations

import importlib
import json
from datetime import datetime

from raglib import config
import raglib.log
from raglib.log import (
    append_record,
    create_run_id,
    save_results,
    write_to_log,
)


def test_importing_log_without_logs_folder_does_nothing(tmp_path, monkeypatch):
    missing = tmp_path / "logs"
    monkeypatch.setattr(config, "LOGS_DIR", missing)
    try:
        importlib.reload(raglib.log)
        assert not missing.exists()
    finally:
        monkeypatch.undo()
        importlib.reload(raglib.log)


def test_write_to_log_prints_and_creates_folder_and_file(tmp_path, monkeypatch, capsys):
    logs = tmp_path / "logs"
    monkeypatch.setattr(config, "LOGS_DIR", logs)
    write_to_log("hello there")
    assert "hello there" in capsys.readouterr().out
    files = list(logs.iterdir())
    assert len(files) == 1
    assert "hello there" in files[0].read_text(encoding="utf-8")


def test_write_to_log_prefixes_the_run_id(tmp_path, monkeypatch, capsys):
    logs = tmp_path / "logs"
    monkeypatch.setattr(config, "LOGS_DIR", logs)
    write_to_log("step done", "run-123")
    assert "run-123" in capsys.readouterr().out
    text = next(logs.iterdir()).read_text(encoding="utf-8")
    assert "run-123" in text
    assert "step done" in text


def test_append_record_adds_one_json_line_per_call(tmp_path):
    append_record({"question": "one"}, logs_dir=tmp_path)
    append_record({"question": "two"}, logs_dir=tmp_path)
    lines = (tmp_path / "qa_log.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["question"] for line in lines] == ["one", "two"]


def test_append_record_keeps_lithuanian_letters(tmp_path):
    append_record({"question": "Koks išbandymo terminas?"}, logs_dir=tmp_path)
    text = (tmp_path / "qa_log.jsonl").read_text(encoding="utf-8")
    assert "išbandymo" in text
    assert "\\u" not in text


def test_save_results_writes_named_timestamped_json_and_returns_path(tmp_path):
    path = save_results("examples", {"answer": "ąčę"}, logs_dir=tmp_path)
    assert path.parent == tmp_path
    assert path.name.startswith("examples_")
    assert path.suffix == ".json"
    assert json.loads(path.read_text(encoding="utf-8")) == {"answer": "ąčę"}


def test_create_run_id_gives_unique_ids():
    assert create_run_id() != create_run_id()


def test_log_module_has_no_clear_log():
    assert not hasattr(raglib.log, "clear_log")


def test_timestamp_now_is_iso_with_seconds():
    stamp = raglib.log.timestamp_now()
    assert datetime.fromisoformat(stamp).microsecond == 0
    assert "T" in stamp
