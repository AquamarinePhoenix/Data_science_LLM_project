from __future__ import annotations

import json

import numpy as np
import pytest

from raglib import config
from raglib.articles import Article, LawVersion
from raglib.chunking import make_chunks
from raglib.index import (
    find_index_problems,
    index_folder,
    list_versions,
    load_index,
)
from raglib import index as index_module

MODEL_A = "qwen3-embedding:0.6b"
MODEL_B = "bge-m3"


@pytest.fixture
def docs_dir(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "old_2026-06-07.docx").write_text("old law")
    (folder / "new_2026-11-01.pdf").write_text("new law")
    return folder


@pytest.fixture
def index_dir(tmp_path):
    return tmp_path / "index"


@pytest.fixture
def laws(docs_dir):
    """Two small law versions, oldest first, as the pipeline passes them to save_index."""
    result = []
    for file_name, valid_from, valid_to in [
        ("old_2026-06-07.docx", "2026-06-07", "2026-10-31"),
        ("new_2026-11-01.pdf", "2026-11-01", ""),
    ]:
        article = Article("1", "Pavadinimas", "Tekstas.", file_name, valid_from, valid_to)
        result.append(LawVersion(docs_dir / file_name, valid_from, valid_to, [article]))
    return result


@pytest.fixture
def chunks(laws):
    return [chunk for law in laws for chunk in make_chunks(law)]


@pytest.fixture
def embeddings(chunks):
    return np.ones((len(chunks), 4))


@pytest.fixture
def saved(laws, chunks, embeddings, docs_dir, index_dir):
    """Save an index for MODEL_A and return its metadata."""
    return index_module.save_index(MODEL_A, laws, chunks, embeddings, index_dir)


def test_index_folder_uses_a_safe_name(index_dir):
    assert index_folder(MODEL_A, index_dir) == index_dir / "qwen3-embedding_0.6b"


def test_index_folder_separates_english_from_lithuanian(index_dir):
    lt_folder = index_folder(MODEL_A, index_dir, "lt")
    en_folder = index_folder(MODEL_A, index_dir, "en")
    assert lt_folder == index_dir / "qwen3-embedding_0.6b"
    assert en_folder == index_dir / "qwen3-embedding_0.6b__en"


def test_different_models_get_different_folders(index_dir):
    assert index_folder(MODEL_A, index_dir) != index_folder(MODEL_B, index_dir)


def test_index_folder_reads_the_default_folder_when_called(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "elsewhere")
    assert index_folder(MODEL_B) == tmp_path / "elsewhere" / "bge-m3"


def test_save_index_saves_files_in_the_model_folder(saved, index_dir):
    folder = index_dir / "qwen3-embedding_0.6b"
    assert (folder / "index.json").exists()
    assert np.load(folder / "embeddings.npy").shape == (2, 4)


def test_save_index_uses_the_default_folder_from_config(
    laws, chunks, embeddings, tmp_path, monkeypatch
):
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "configured")
    index_module.save_index(MODEL_A, laws, chunks, embeddings)
    assert (tmp_path / "configured" / "qwen3-embedding_0.6b" / "index.json").exists()


def test_save_index_prints_where_it_saved(laws, chunks, embeddings, index_dir, capsys):
    index_module.save_index(MODEL_A, laws, chunks, embeddings, index_dir)
    out = capsys.readouterr().out
    assert str(index_dir / "qwen3-embedding_0.6b" / "index.json") in out
    assert str(index_dir / "qwen3-embedding_0.6b" / "embeddings.npy") in out


def test_metadata_records_model_and_newest_version(saved, index_dir):
    assert saved["embedding_model"] == MODEL_A
    assert saved["newest_version"] == "2026-11-01"
    assert len(saved["chunks"]) == 2
    file_on_disk = index_dir / "qwen3-embedding_0.6b" / "index.json"
    on_disk = json.loads(file_on_disk.read_text("utf-8"))
    assert on_disk["embedding_model"] == MODEL_A
    assert on_disk["newest_version"] == "2026-11-01"


def test_metadata_lists_every_file_with_its_counts_and_fingerprint(saved):
    names = [info["name"] for info in saved["files"]]
    assert names == ["old_2026-06-07.docx", "new_2026-11-01.pdf"]
    assert saved["files"][0]["article_count"] == 1
    assert saved["files"][0]["chunk_count"] == 1
    assert len(saved["files"][0]["sha256"]) == 64


def test_saving_a_second_model_leaves_the_first_untouched(
    saved, laws, chunks, embeddings, index_dir
):
    first = index_dir / "qwen3-embedding_0.6b"
    before = (first / "index.json").read_bytes(), (first / "embeddings.npy").read_bytes()
    index_module.save_index(MODEL_B, laws, chunks, embeddings, index_dir)
    after = (first / "index.json").read_bytes(), (first / "embeddings.npy").read_bytes()
    assert before == after
    assert (index_dir / "bge-m3" / "index.json").exists()


def test_load_index_returns_metadata_and_embeddings(saved, index_dir):
    metadata, embeddings = load_index(MODEL_A, index_dir)
    assert metadata["embedding_model"] == MODEL_A
    assert embeddings.shape == (len(metadata["chunks"]), 4)


def test_load_index_reads_the_default_folder_from_config(
    laws, chunks, embeddings, tmp_path, monkeypatch
):
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "configured")
    index_module.save_index(MODEL_A, laws, chunks, embeddings)
    metadata, _ = load_index(MODEL_A)
    assert metadata["embedding_model"] == MODEL_A


def test_load_index_without_index_names_the_build_command(index_dir):
    with pytest.raises(FileNotFoundError) as error:
        load_index(MODEL_B, index_dir)
    message = str(error.value)
    assert "build-index" in message
    assert MODEL_B in message


def test_load_index_refuses_metadata_from_another_model(saved, index_dir):
    # put the first model's index where the second model looks
    index_folder(MODEL_A, index_dir).rename(index_folder(MODEL_B, index_dir))
    with pytest.raises(RuntimeError):
        load_index(MODEL_B, index_dir)


def test_load_index_refuses_different_numbers_of_passages_and_vectors(
    laws, chunks, index_dir
):
    index_module.save_index(MODEL_A, laws, chunks, np.ones((len(chunks) + 1, 4)), index_dir)
    with pytest.raises(RuntimeError, match="broken"):
        load_index(MODEL_A, index_dir)


def test_no_problems_when_nothing_changed(saved, docs_dir):
    assert find_index_problems(saved, docs_dir) == []


def test_find_index_problems_reads_the_default_docs_folder_from_config(
    saved, docs_dir, monkeypatch
):
    monkeypatch.setattr(config, "DOCS_DIR", docs_dir)
    assert find_index_problems(saved) == []


def test_changed_file_is_reported(saved, docs_dir):
    (docs_dir / "old_2026-06-07.docx").write_text("edited")
    problems = find_index_problems(saved, docs_dir)
    assert len(problems) == 1
    assert "old_2026-06-07.docx" in problems[0]


def test_new_file_is_reported(saved, docs_dir):
    (docs_dir / "extra_2027-01-01.docx").write_text("extra")
    problems = find_index_problems(saved, docs_dir)
    assert len(problems) == 1
    assert "extra_2027-01-01.docx" in problems[0]


def test_word_lock_files_and_other_file_types_are_not_reported(saved, docs_dir):
    (docs_dir / "~$old_2026-06-07.docx").write_text("lock")
    (docs_dir / "notes.txt").write_text("notes")
    assert find_index_problems(saved, docs_dir) == []


def test_removed_file_is_reported(saved, docs_dir):
    (docs_dir / "new_2026-11-01.pdf").unlink()
    problems = find_index_problems(saved, docs_dir)
    assert len(problems) == 1
    assert "new_2026-11-01.pdf" in problems[0]


def test_changed_chunk_size_is_reported(saved, docs_dir, monkeypatch):
    monkeypatch.setattr(config, "MAX_CHUNK_CHARS", config.MAX_CHUNK_CHARS + 100)
    problems = find_index_problems(saved, docs_dir)
    assert len(problems) == 1
    assert "chunk" in problems[0].lower()


def test_list_versions_is_sorted_oldest_first(saved):
    # the metadata lists them newest first here, to see that the function sorts
    saved["files"].reverse()
    versions = list_versions(saved)
    assert [v["valid_from"] for v in versions] == ["2026-06-07", "2026-11-01"]


def test_index_module_has_no_build_index_or_model_listing():
    assert not hasattr(index_module, "build_index")
    assert not hasattr(index_module, "built_embedding_models")
