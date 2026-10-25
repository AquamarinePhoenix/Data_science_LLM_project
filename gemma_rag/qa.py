"""Put the pieces together: search, answer, and save a record of the question."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import config
from answer import answer_question
from indexer import index_problems, load_index
from search import active_settings, search


class Assistant:
    """Loads the index once and answers questions from it."""

    def __init__(
        self,
        valid_from: str | None = None,
        use_word_list: bool | None = None,
        use_keyword_bonus: bool | None = None,
    ):
        self.metadata, self.embeddings = load_index()
        self.valid_from = valid_from
        self.use_word_list = (
            config.USE_WORD_LIST if use_word_list is None else use_word_list
        )
        self.use_keyword_bonus = (
            config.USE_KEYWORD_BONUS
            if use_keyword_bonus is None
            else use_keyword_bonus
        )
        self.search_settings = active_settings(
            self.use_word_list, self.use_keyword_bonus
        )

        problems = index_problems(self.metadata)
        if problems:
            details = "\n  - ".join(problems)
            raise RuntimeError(
                "The search index is out of date:\n  - "
                f"{details}\nRun: python app.py build-index"
            )

    def retrieve(
        self,
        question: str,
    ) -> tuple[dict, list[dict], list[str]]:
        """Search only, without calling the answer model."""
        return search(
            question,
            self.metadata,
            self.embeddings,
            valid_from=self.valid_from,
            use_word_list=self.use_word_list,
            use_keyword_bonus=self.use_keyword_bonus,
        )

    def ask(
        self,
        question: str,
        mode: str = "ask",
        question_id: str | None = None,
        expected_articles: list[str] | None = None,
    ) -> dict:
        """Answer one question and append the full record to the log."""
        started = time.perf_counter()

        version, retrieved, retrieval_queries = self.retrieve(question)

        result = answer_question(question, retrieved, version)
        elapsed = time.perf_counter() - started

        used_ids = {item["chunk_id"] for item in result["used_passages"]}
        for item in retrieved:
            item["used_in_prompt"] = item["chunk_id"] in used_ids

        response = result["ollama_response"]
        prompt_tokens = response.get("prompt_eval_count", 0)
        answer_tokens = response.get("eval_count", 0)

        record = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "mode": mode,
            "question_id": question_id,
            "question": question,
            "language": result["language"],
            "expected_articles": expected_articles,
            "retrieval_queries": retrieval_queries,
            "retrieval_settings": self.search_settings,
            "version": {
                "valid_from": version["valid_from"],
                "valid_to": version["valid_to"],
                "source_file": version["name"],
            },
            "retrieved": retrieved,
            "answer": result["answer"],
            "quotes": result["quotes"],
            "notice": result["notice"],
            "models": {
                "answer": config.ANSWER_MODEL,
                "embedding": config.EMBEDDING_MODEL,
            },
            "settings": {
                "top_k": config.TOP_K,
                "keyword_weight": self.search_settings["keyword_weight"],
                "temperature": config.TEMPERATURE,
                "top_p": config.TOP_P,
                "seed": config.SEED,
                "num_ctx": config.NUM_CTX,
                "num_predict": config.NUM_PREDICT,
                "max_context_chars": config.MAX_CONTEXT_CHARS,
                "max_chunk_chars": config.MAX_CHUNK_CHARS,
                "embedding_instruction": config.EMBEDDING_INSTRUCTION,
                "use_word_list": self.use_word_list,
                "use_keyword_bonus": self.use_keyword_bonus,
            },
            "tokens": {
                "prompt": prompt_tokens,
                "answer": answer_tokens,
                "total": prompt_tokens + answer_tokens,
            },
            "elapsed_seconds": round(elapsed, 2),
            "index_created_at": self.metadata["created_at"],
            "prompt_chars": len(result["prompt"]),
        }

        append_log(record)
        return record


def append_log(record: dict, logs_dir: str | Path = config.LOGS_DIR) -> None:
    """Add one JSON object as a line to logs/qa_log.jsonl."""
    logs_dir = Path(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)

    with open(logs_dir / "qa_log.jsonl", "a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
