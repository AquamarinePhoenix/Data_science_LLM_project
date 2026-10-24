import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import faiss
import numpy as np
from docx import Document

from main import show_menu
from raglib import answer as answer_module
from raglib.chunking import make_chunks
from raglib import index as index_module
from raglib.ingest import (
    clean_text,
    html_to_text,
    iter_local_documents,
    read_file,
    read_url,
    source_record,
    stable_id,
)
from raglib import pipeline as pipeline_module
from raglib.pipeline import (
    ingest_files,
    run_stage,
    transform_documents,
    validate_documents,
)
from raglib.log import create_run_id


class ChunkingTests(unittest.TestCase):
    def setUp(self):
        self.doc = {
            "document_id": "doc1",
            "document": "Test law",
            "source": "https://example.test/law",
            "language": "lt",
            "retrieved_at": "2026-01-01T00:00:00+00:00",
            "text": (
                "1 straipsnis. Bendrosios nuostatos\n"
                "Pirmas tekstas.\n\n"
                "2 straipsnis. Kitos nuostatos\n"
                "Antras tekstas."
            ),
        }

    def test_primary_chunking_detects_articles_and_preserves_source(self):
        chunks = make_chunks(self.doc, max_chars=100, overlap=10)

        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(all(c["source"] == self.doc["source"] for c in chunks))
        self.assertTrue(any(c["article_number"] == "1" for c in chunks))
        self.assertTrue(any(c["article_number"] == "2" for c in chunks))

    def test_chunking_handles_empty_document(self):
        doc = {**self.doc, "text": ""}
        self.assertEqual(make_chunks(doc), [])

    def test_chunking_handles_whitespace_only_document(self):
        doc = {**self.doc, "text": " \n\t  "}
        self.assertEqual(make_chunks(doc), [])

    def test_chunking_handles_document_without_article_headings(self):
        doc = {**self.doc, "text": "A paragraph without an article heading."}
        chunks = make_chunks(doc)
        self.assertEqual(len(chunks), 1)
        self.assertIsNone(chunks[0]["article_number"])

    def test_chunking_preserves_metadata(self):
        chunks = make_chunks(self.doc)
        self.assertTrue(chunks)
        for chunk in chunks:
            self.assertEqual(chunk["document_id"], self.doc["document_id"])
            self.assertEqual(chunk["document"], self.doc["document"])
            self.assertEqual(chunk["source"], self.doc["source"])
            self.assertEqual(chunk["language"], self.doc["language"])
            self.assertEqual(chunk["retrieved_at"], self.doc["retrieved_at"])

    def test_chunk_ids_are_deterministic(self):
        first = make_chunks(self.doc)
        second = make_chunks(self.doc)
        self.assertEqual(
            [chunk["chunk_id"] for chunk in first],
            [chunk["chunk_id"] for chunk in second],
        )


class MainMenuTests(unittest.TestCase):
    def test_show_menu_reminds_user_of_all_options(self):
        with patch("main.write_to_log") as write_to_log:
            show_menu()

        self.assertEqual(
            [call.args[0] for call in write_to_log.call_args_list],
            [
                "Lithuanian Labour Law RAG",
                "Options:",
                "1. Ingest documents",
                "2. Ask a question",
                "3. Exit",
            ],
        )


class IngestTests(unittest.TestCase):
    def test_stable_id_is_deterministic_and_source_sensitive(self):
        self.assertEqual(stable_id("text", "source"), stable_id("text", "source"))
        self.assertNotEqual(stable_id("text", "source"), stable_id("text", "other"))
        self.assertEqual(len(stable_id("text", "source")), 20)

    def test_clean_text_removes_nulls_and_collapses_whitespace(self):
        self.assertEqual(
            clean_text("  First\tline\x00\n\n\nSecond line  "),
            "First line \n\nSecond line",
        )

    def test_html_to_text_extracts_title_and_visible_content(self):
        html = """
        <html>
          <head><title>Labour law</title><style>.hidden {}</style></head>
          <body>
            <nav>Navigation</nav>
            <h1>Employment</h1>
            <p>First paragraph.</p>
            <p>First paragraph.</p>
            <script>alert("ignored")</script>
            <li>Important item</li>
          </body>
        </html>
        """

        text, title = html_to_text(html)

        self.assertEqual(title, "Labour law")
        self.assertIn("Employment", text)
        self.assertIn("First paragraph.", text)
        self.assertIn("Important item", text)
        self.assertNotIn("Navigation", text)
        self.assertNotIn("ignored", text)
        self.assertEqual(text.count("First paragraph."), 1)

    def test_read_file_supports_text_html_and_docx(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            text_path = root / "notes.txt"
            html_path = root / "page.html"
            docx_path = root / "document.docx"

            text_path.write_text("  Plain\x00 text  ", encoding="utf-8")
            html_path.write_text(
                "<title>Page title</title><p>HTML text</p>",
                encoding="utf-8",
            )
            document = Document()
            document.add_paragraph("DOCX text")
            document.save(docx_path)

            self.assertEqual(read_file(text_path), ("Plain text", "notes"))
            self.assertEqual(read_file(html_path), ("HTML text", "Page title"))
            self.assertEqual(read_file(docx_path), ("DOCX text", "document"))

    def test_read_file_rejects_unsupported_extensions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            path.write_text("value", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Unsupported file type"):
                read_file(path)

    def test_read_url_validates_url_before_request(self):
        with patch("raglib.ingest.requests.get") as request:
            with self.assertRaisesRegex(ValueError, "Only http"):
                read_url("ftp://example.test/page")

            request.assert_not_called()

    def test_read_url_parses_html_response(self):
        response = Mock()
        response.headers = {"content-type": "text/html; charset=utf-8"}
        response.text = "<title>Remote page</title><p>Remote text</p>"

        with patch("raglib.ingest.requests.get", return_value=response) as request:
            result = read_url("https://example.test/page", timeout=7)

        request.assert_called_once()
        self.assertEqual(request.call_args.kwargs["timeout"], 7)
        self.assertEqual(result, ("Remote text", "Remote page"))
        response.raise_for_status.assert_called_once_with()

    def test_read_url_propagates_http_errors(self):
        response = Mock()
        response.raise_for_status.side_effect = Exception("HTTP failure")

        with patch("raglib.ingest.requests.get", return_value=response):
            with self.assertRaisesRegex(Exception, "HTTP failure"):
                read_url("https://example.test/page")

    def test_iter_local_documents_reads_supported_files_recursively(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            nested = root / "nested"
            nested.mkdir()
            (root / "ignored.csv").write_text("ignored", encoding="utf-8")
            (nested / "notes.txt").write_text("Local text", encoding="utf-8")

            documents = list(iter_local_documents([root]))

        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0]["document"], "notes")
        self.assertEqual(documents[0]["text"], "Local text")
        self.assertEqual(documents[0]["source"], str((nested / "notes.txt").resolve()))
        self.assertEqual(documents[0]["language"], "unknown")

    def test_source_record_contains_stable_metadata(self):
        record = source_record("Text", "Title", "source", language="lt")

        self.assertEqual(record["document_id"], stable_id("Text", "source"))
        self.assertEqual(record["document"], "Title")
        self.assertEqual(record["source"], "source")
        self.assertEqual(record["language"], "lt")
        self.assertEqual(record["text"], "Text")
        self.assertTrue(record["retrieved_at"].endswith("+00:00"))


class IndexTests(unittest.TestCase):
    def test_load_chunks_returns_empty_list_when_optional_file_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            chunks_path = Path(directory) / "missing.jsonl"

            with patch.object(index_module, "CHUNKS_PATH", chunks_path):
                self.assertEqual(index_module.load_chunks(required=False), [])
                with self.assertRaisesRegex(FileNotFoundError, "No index found"):
                    index_module.load_chunks()

    def test_load_chunks_reads_json_lines_and_skips_blank_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            chunks_path = Path(directory) / "chunks.jsonl"
            chunks_path.write_text(
                '{"chunk_id": "one"}\n\n{"chunk_id": "two"}\n',
                encoding="utf-8",
            )

            with patch.object(index_module, "CHUNKS_PATH", chunks_path):
                self.assertEqual(
                    index_module.load_chunks(),
                    [{"chunk_id": "one"}, {"chunk_id": "two"}],
                )

    def test_add_documents_creates_faiss_index_and_persists_chunks(self):
        document = {
            "document_id": "doc1",
            "document": "Test law",
            "source": "source-1",
            "language": "en",
            "retrieved_at": "2026-01-01T00:00:00+00:00",
            "text": "Article 1. Employment terms.\n\nArticle 2. Leave terms.",
        }

        class FakeModel:
            def encode(self, texts, **kwargs):
                del kwargs
                return np.arange(len(texts) * 3, dtype=np.float32).reshape(
                    len(texts), 3
                )

        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            index_path = data_dir / "faiss.index"
            chunks_path = data_dir / "chunks.jsonl"

            with patch.object(index_module, "DATA_DIR", data_dir), patch.object(
                index_module, "INDEX_PATH", index_path
            ), patch.object(index_module, "CHUNKS_PATH", chunks_path):
                added = index_module.add_documents([document], FakeModel())

            stored_index = faiss.read_index(str(index_path))
            stored_chunks = [
                json.loads(line)
                for line in chunks_path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(added, 2)
        self.assertEqual(stored_index.ntotal, 2)
        self.assertEqual(len(stored_chunks), 2)
        self.assertEqual(
            [chunk["article_number"] for chunk in stored_chunks],
            ["1", "2"],
        )

    def test_add_documents_does_not_add_duplicate_chunks(self):
        document = {
            "document_id": "doc1",
            "document": "Test law",
            "source": "source-1",
            "language": "en",
            "retrieved_at": "2026-01-01T00:00:00+00:00",
            "text": "Article 1. Employment terms.",
        }

        class FakeModel:
            def encode(self, texts, **kwargs):
                del kwargs
                return np.ones((len(texts), 3), dtype=np.float32)

        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            paths = {
                "DATA_DIR": data_dir,
                "INDEX_PATH": data_dir / "faiss.index",
                "CHUNKS_PATH": data_dir / "chunks.jsonl",
            }

            with patch.multiple(index_module, **paths):
                self.assertEqual(index_module.add_documents([document], FakeModel()), 1)
                self.assertEqual(index_module.add_documents([document], FakeModel()), 0)
                stored_index = faiss.read_index(str(paths["INDEX_PATH"]))

        self.assertEqual(stored_index.ntotal, 1)

    def test_search_returns_scored_chunks_in_faiss_order(self):
        chunks = [
            {"chunk_id": "first", "text": "First passage"},
            {"chunk_id": "second", "text": "Second passage"},
        ]

        class FakeModel:
            def encode(self, texts, **kwargs):
                del texts, kwargs
                return np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            index_path = data_dir / "faiss.index"
            chunks_path = data_dir / "chunks.jsonl"
            index = faiss.IndexFlatIP(3)
            index.add(
                np.array(
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    dtype=np.float32,
                )
            )
            faiss.write_index(index, str(index_path))
            chunks_path.write_text(
                "\n".join(json.dumps(chunk) for chunk in chunks),
                encoding="utf-8",
            )

            with patch.object(index_module, "INDEX_PATH", index_path), patch.object(
                index_module, "CHUNKS_PATH", chunks_path
            ):
                results = index_module.search("query", FakeModel(), top_k=1)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["chunk_id"], "first")
        self.assertEqual(results[0]["score"], 1.0)

    def test_search_returns_empty_list_when_chunks_are_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            index_path = Path(directory) / "faiss.index"
            chunks_path = Path(directory) / "chunks.jsonl"
            faiss.write_index(faiss.IndexFlatIP(3), str(index_path))
            chunks_path.write_text("", encoding="utf-8")

            with patch.object(index_module, "INDEX_PATH", index_path), patch.object(
                index_module, "CHUNKS_PATH", chunks_path
            ):
                self.assertEqual(index_module.search("query", Mock()), [])


class AnswerTests(unittest.TestCase):
    def test_build_context_formats_all_chunk_fields(self):
        chunks = [
            {
                "document": "Labour code",
                "article_heading": "Article 1",
                "language": "en",
                "source": "https://example.test/law",
                "retrieved_at": "2026-01-01T00:00:00+00:00",
                "text": "Employment terms.",
            },
            {
                "document": "Second document",
                "text": "Leave terms.",
            },
        ]

        context = answer_module.build_context(chunks)

        self.assertIn("[S1]", context)
        self.assertIn("Document: Labour code", context)
        self.assertIn("Provision: Article 1", context)
        self.assertIn("Source: https://example.test/law", context)
        self.assertIn("Text:\nEmployment terms.", context)
        self.assertIn("[S2]", context)
        self.assertIn("Provision: Article not detected", context)
        self.assertIn("Document: Second document", context)
        self.assertIn("Text:\nLeave terms.", context)
        self.assertEqual(context.count("\n\n---\n\n"), 1)

    def test_build_context_returns_empty_string_for_no_chunks(self):
        self.assertEqual(answer_module.build_context([]), "")

    def test_answer_question_posts_prompt_and_returns_trimmed_content(self):
        response = Mock()
        response.json.return_value = {
            "message": {"content": "  Answer with citation.  "}
        }
        chunks = [
            {
                "document": "Labour code",
                "article_heading": "Article 1",
                "language": "en",
                "source": "source",
                "retrieved_at": "timestamp",
                "text": "Employment terms.",
            }
        ]

        with patch.object(
            answer_module,
            "OLLAMA_URL",
            "http://ollama.test",
        ), patch.object(answer_module, "OLLAMA_MODEL", "test-model"), patch.object(
            answer_module, "OLLAMA_TEMPERATURE", 0.2
        ), patch.object(
            answer_module, "OLLAMA_TIMEOUT", 17
        ), patch.object(
            answer_module.requests, "post", return_value=response
        ) as post:
            result = answer_module.answer_question("What are the terms?", chunks)

        self.assertEqual(result, "Answer with citation.")
        post.assert_called_once()
        self.assertEqual(post.call_args.args[0], "http://ollama.test/api/chat")
        self.assertEqual(post.call_args.kwargs["timeout"], 17)
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "test-model")
        self.assertFalse(payload["stream"])
        self.assertFalse(payload["think"])
        self.assertEqual(
            payload["options"],
            {"temperature": 0.2, "num_predict": answer_module.OLLAMA_NUM_PREDICT},
        )
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(payload["messages"][0]["content"], answer_module.SYSTEM_PROMPT)
        self.assertEqual(payload["messages"][1]["role"], "user")
        self.assertIn("What are the terms?", payload["messages"][1]["content"])
        self.assertIn("Employment terms.", payload["messages"][1]["content"])
        response.raise_for_status.assert_called_once_with()
        response.json.assert_called_once_with()

    def test_answer_question_returns_empty_string_when_content_is_missing(self):
        response = Mock()
        response.json.return_value = {}

        with patch.object(answer_module.requests, "post", return_value=response):
            self.assertEqual(answer_module.answer_question("Question", []), "")

        response.raise_for_status.assert_called_once_with()
        response.json.assert_called_once_with()


class PipelineTests(unittest.TestCase):
    def test_run_tests_reports_success_for_project_suite(self):
        with patch.object(pipeline_module, "PROJECT_ROOT", Path(".")), \
             patch.object(pipeline_module, "write_to_log"):
            with patch.object(pipeline_module.unittest.TestLoader, "discover") as discover:
                discover.return_value = unittest.TestSuite()
                self.assertTrue(pipeline_module.run_tests())
                discover.assert_called_once()

    def test_run_pipeline_runs_tests_validation_and_main_process(self):
        main_process = Mock()
        with patch.object(pipeline_module, "run_tests", return_value=True) as run_tests, \
             patch.object(pipeline_module, "validate_pipeline", return_value=True) as validate, \
             patch.object(pipeline_module, "write_to_log"):
            result = pipeline_module.run_pipeline(main_process)

        self.assertEqual(result, 0)
        run_tests.assert_called_once_with()
        validate.assert_called_once_with()
        main_process.assert_called_once_with()

    def test_run_pipeline_does_not_start_main_when_tests_fail(self):
        main_process = Mock()
        with patch.object(pipeline_module, "run_tests", return_value=False), \
             patch.object(pipeline_module, "validate_pipeline") as validate, \
             patch.object(pipeline_module, "write_to_log"):
            result = pipeline_module.run_pipeline(main_process)

        self.assertEqual(result, 1)
        validate.assert_not_called()
        main_process.assert_not_called()

    def test_run_stage_returns_result_and_logs_completion(self):
        with patch.object(pipeline_module, "write_to_log") as write_to_log:
            result = pipeline_module.run_stage(
                "Test stage",
                lambda: "success",
                "run-1",
            )

        self.assertEqual(result, "success")
        messages = [call.args[0] for call in write_to_log.call_args_list]
        self.assertEqual(messages, [
            "Starting stage: Test stage",
            "Completed stage: Test stage",
        ])

    def test_run_stage_logs_failure_and_reraises(self):
        with patch.object(pipeline_module, "write_to_log") as write_to_log:
            with self.assertRaisesRegex(ValueError, "broken"):
                pipeline_module.run_stage(
                    "Failing stage",
                    lambda: (_ for _ in ()).throw(ValueError("broken")),
                    "run-1",
                )

        self.assertIn(
            "FAILED stage: Failing stage | ValueError: broken",
            write_to_log.call_args_list[1].args[0],
        )

    def test_ingest_local_documents_coordinates_empty_workflow(self):
        with patch.object(pipeline_module, "create_run_id", return_value="run-1"), \
             patch.object(pipeline_module, "iter_local_documents", return_value=iter(())), \
             patch.object(pipeline_module, "write_to_log"):
            result = pipeline_module.ingest_local_documents([Path("docs")])

        self.assertEqual(result, 1)

    def test_ingest_local_documents_loads_model_and_updates_index(self):
        documents = [{"document_id": "doc-1", "source": "source", "text": "Text"}]
        model = object()

        with patch.object(pipeline_module, "create_run_id", return_value="run-1"), \
             patch.object(pipeline_module, "iter_local_documents", return_value=iter(documents)), \
             patch.object(pipeline_module, "get_model", return_value=model) as get_model, \
             patch.object(pipeline_module, "add_documents", return_value=3) as add_documents, \
             patch.object(pipeline_module, "write_to_log"):
            result = pipeline_module.ingest_local_documents([Path("docs")])

        self.assertEqual(result, 0)
        get_model.assert_called_once_with()
        add_documents.assert_called_once_with(documents, model)

    def test_ingest_files_reads_documents_through_a_pipeline_stage(self):
        documents = [{"document_id": "doc-1", "text": "Text"}]
        with patch.object(
            pipeline_module,
            "iter_local_documents",
            return_value=iter(documents),
        ) as iter_documents, patch.object(
            pipeline_module,
            "write_to_log",
        ):
            result = ingest_files([Path("docs")], "run-1")

        self.assertEqual(result, documents)
        iter_documents.assert_called_once_with([Path("docs")])

    def test_validate_documents_rejects_missing_required_content(self):
        documents = [
            {"document_id": "doc-1", "source": "source", "text": " "},
            {"document_id": "doc-2", "text": "Text"},
        ]

        with patch.object(pipeline_module, "write_to_log"):
            with self.assertRaisesRegex(ValueError, "No valid documents"):
                validate_documents(documents, "run-1")

    def test_validate_documents_keeps_only_valid_documents(self):
        valid = {"document_id": "doc-1", "source": "source", "text": "Text"}
        documents = [valid, {"document_id": "doc-2", "text": "Missing source"}]

        with patch.object(pipeline_module, "write_to_log"):
            result = validate_documents(documents, "run-1")

        self.assertEqual(result, [valid])

    def test_transform_documents_loads_model_and_updates_index(self):
        documents = [{"document_id": "doc-1", "source": "source", "text": "Text"}]
        model = object()
        with patch.object(pipeline_module, "get_model", return_value=model) as get_model, \
             patch.object(pipeline_module, "add_documents", return_value=2) as add_documents, \
             patch.object(pipeline_module, "write_to_log"):
            result = transform_documents(documents, "run-1")

        self.assertEqual(result, 2)
        get_model.assert_called_once_with()
        add_documents.assert_called_once_with(documents, model)

    def test_ingest_web_documents_skips_empty_pages(self):
        with patch.object(pipeline_module, "create_run_id", return_value="run-1"), \
             patch.object(pipeline_module, "read_url", return_value=("", "Empty")), \
             patch.object(pipeline_module, "get_model") as get_model, \
             patch.object(pipeline_module, "write_to_log"):
            result = pipeline_module.ingest_web_documents(["https://example.test/empty"])

        self.assertEqual(result, 1)
        get_model.assert_not_called()

    def test_ingest_web_documents_adds_nonempty_pages(self):
        model = object()

        with patch.object(pipeline_module, "create_run_id", return_value="run-1"), \
             patch.object(pipeline_module, "read_url", return_value=("Text", "Title")), \
             patch.object(
                 pipeline_module,
                 "source_record",
                 return_value={
                     "document_id": "doc-1",
                     "source": "https://example.test/page",
                     "text": "Text",
                 },
             ) as source_record, \
             patch.object(pipeline_module, "get_model", return_value=model), \
             patch.object(pipeline_module, "add_documents", return_value=1) as add_documents, \
             patch.object(pipeline_module, "write_to_log"):
            result = pipeline_module.ingest_web_documents(["https://example.test/page"])

        self.assertEqual(result, 0)
        source_record.assert_called_once_with(
            "Text",
            "Title",
            "https://example.test/page",
        )
        add_documents.assert_called_once_with(
            [{
                "document_id": "doc-1",
                "source": "https://example.test/page",
                "text": "Text",
            }],
            model,
        )

    def test_answer_user_question_returns_zero_without_evidence(self):
        with patch.object(pipeline_module, "create_run_id", return_value="run-1"), \
             patch.object(pipeline_module, "get_model", return_value=object()), \
             patch.object(pipeline_module, "search", return_value=[]), \
             patch.object(pipeline_module, "answer_question") as answer_question, \
             patch.object(pipeline_module, "write_to_log"):
            result = pipeline_module.answer_user_question("Question", top_k=3)

        self.assertEqual(result, 0)
        answer_question.assert_not_called()

    def test_answer_user_question_generates_answer(self):
        chunks = [{"score": 0.9, "document": "Law", "text": "Evidence"}]
        with patch.object(pipeline_module, "create_run_id", return_value="run-1"), \
             patch.object(pipeline_module, "get_model", return_value="model"), \
             patch.object(pipeline_module, "search", return_value=chunks) as search, \
             patch.object(pipeline_module, "answer_question", return_value="Answer") as answer, \
             patch.object(pipeline_module, "write_to_log"):
            result = pipeline_module.answer_user_question("Question", top_k=3)

        self.assertEqual(result, 0)
        search.assert_called_once_with("Question", "model", top_k=3)
        answer.assert_called_once_with("Question", chunks)

    def test_verify_index_requires_matching_faiss_and_chunk_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index_path = root / "faiss.index"
            chunks_path = root / "chunks.jsonl"
            index = faiss.IndexFlatIP(2)
            index.add(np.array([[1.0, 0.0]], dtype=np.float32))
            faiss.write_index(index, str(index_path))
            chunks_path.write_text('{"chunk_id": "one"}\n', encoding="utf-8")

            with patch.object(pipeline_module, "INDEX_PATH", index_path), \
                 patch.object(pipeline_module, "CHUNKS_PATH", chunks_path), \
                 patch.object(index_module, "CHUNKS_PATH", chunks_path):
                self.assertTrue(pipeline_module.verify_index())
                chunks_path.write_text("", encoding="utf-8")
                self.assertFalse(pipeline_module.verify_index())

    def test_validate_pipeline_checks_configuration_and_creates_data_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory) / "new-data"
            with patch.object(pipeline_module, "DATA_DIR", data_dir), \
                 patch.object(pipeline_module, "EMBEDDING_MODEL", "test-model"), \
                 patch.object(pipeline_module, "OLLAMA_URL", "http://localhost:11434"), \
                 patch.object(pipeline_module, "write_to_log"):
                self.assertTrue(pipeline_module.validate_pipeline())

            self.assertTrue(data_dir.is_dir())

    def test_validate_pipeline_rejects_invalid_ollama_url(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(pipeline_module, "DATA_DIR", Path(directory)), \
                 patch.object(pipeline_module, "OLLAMA_URL", "localhost:11434"), \
                 patch.object(pipeline_module, "write_to_log"):
                self.assertFalse(pipeline_module.validate_pipeline())


def test_pipeline_stage():
    run_id = create_run_id()

    result = run_stage(
        "Test stage",
        lambda: "Success",
        run_id,
    )

    assert result == "Success"

    try:
        run_stage(
            "Failing test stage",
            lambda: 1 / 0,
            run_id,
        )
    except ZeroDivisionError:
        pass
    else:
        raise AssertionError("Expected ZeroDivisionError")

    print("Pipeline stage tests passed.")

if __name__ == "__main__":
    test_pipeline_stage()
    unittest.main()