from __future__ import annotations

import pytest

import raglib.answer
import raglib.quotes
from raglib import config
from raglib.answer import build_prompt, detect_language, strip_thinking

SENTENCE = "Tėvystės atostogos suteikiamos darbuotojui per tris mėnesius nuo vaiko gimimo."
VERSION = {"name": "code_2026-11-01.docx", "valid_from": "2026-11-01", "valid_to": "2027-01-01"}


def make_passage(article="36", text=None):
    return {
        "article": article,
        "title": "Tėvystės atostogos",
        "text": text or f"{article} straipsnis. Tėvystės atostogos\n{SENTENCE}",
        "source_file": "code_2026-11-01.docx",
        "valid_from": "2026-11-01",
        "valid_to": "2027-01-01",
    }


class FakeGenerate:
    def __init__(self, text):
        self.text = text
        self.models = []
        self.systems = []

    def __call__(self, prompt, system, answer_model):
        self.models.append(answer_model)
        self.systems.append(system)
        return {"response": self.text, "prompt_eval_count": 10, "eval_count": 5}


def patch_generate(monkeypatch, text):
    fake = FakeGenerate(text)
    monkeypatch.setattr(raglib.answer, "generate", fake)
    monkeypatch.setattr(raglib.quotes, "generate", fake)
    return fake


@pytest.mark.parametrize(
    "text, expected",
    [
        ("What is 'išeitinė išmoka' and when is it paid?", "en"),
        ("How long is paternity leave for a father?", "en"),
        ("Koks yra maksimalus išbandymo terminas?", "lt"),
        ("Kiek trunka tėvystės atostogos?", "lt"),
        ("Ar darbdavys privalo leisti darbuotojui dirbti nuotoliniu būdu?", "lt"),
        ("išeitinė išmoka", "lt"),
    ],
)
def test_detect_language(text, expected):
    assert detect_language(text) == expected


def test_prompt_has_article_label_and_version_dates():
    prompt, used = build_prompt("Kiek trunka?", [make_passage("36")], VERSION, "lt")
    assert "[36]" in prompt
    assert "2026-11-01" in prompt
    assert "2027-01-01" in prompt
    assert used == [make_passage("36")]


def test_prompt_asks_for_english_answer():
    prompt, _ = build_prompt("How long?", [make_passage()], VERSION, "en")
    assert "Answer in English." in prompt


def test_prompt_asks_for_lithuanian_answer():
    prompt, _ = build_prompt("Kiek trunka?", [make_passage()], VERSION, "lt")
    assert "Answer in Lithuanian." in prompt


def test_prompt_drops_passages_that_do_not_fit(monkeypatch):
    monkeypatch.setattr(config, "MAX_CONTEXT_CHARS", 700)
    retrieved = [make_passage(str(n), "x" * 300) for n in (1, 2, 3, 4, 5)]
    prompt, used = build_prompt("Kiek?", retrieved, VERSION, "lt")
    assert 1 <= len(used) < 5
    assert "[5]" not in prompt


def test_prompt_keeps_one_shortened_excerpt_when_none_fit(monkeypatch):
    monkeypatch.setattr(config, "MAX_CONTEXT_CHARS", 300)
    long_text = "y" * 5000
    prompt, used = build_prompt("Kiek?", [make_passage("36", long_text)], VERSION, "lt")
    assert len(used) == 1
    assert "[36]" in prompt
    assert long_text not in prompt
    assert prompt.count("y") < 1000


def test_strip_thinking_removes_think_tags():
    assert strip_thinking("<think>hidden\nplan</think>Visible answer").strip() == "Visible answer"


def test_strip_thinking_removes_thinking_tags():
    assert strip_thinking("<thinking>hidden</thinking> Visible answer").strip() == "Visible answer"


def test_strip_thinking_lives_in_the_answer_module():
    assert raglib.answer.strip_thinking.__module__ == "raglib.answer"


def test_ask_answer_model_uses_chosen_model_and_returns_all_keys(monkeypatch):
    fake = patch_generate(monkeypatch, f'Atsakymas [36].\n[36] "{SENTENCE}"')
    result = raglib.answer.ask_answer_model("Kiek trunka tėvystės atostogos?", [make_passage()], VERSION, "model-x")
    assert fake.models == ["model-x"]
    assert fake.systems[0] == config.SYSTEM_PROMPT
    assert set(result) == {
        "answer", "language", "notice", "prompt", "used_passages", "ollama_response",
    }
    assert result["language"] == "lt"
    assert result["used_passages"] == [make_passage()]
    assert result["ollama_response"]["eval_count"] == 5


def test_ask_answer_model_returns_the_model_text_without_thinking(monkeypatch):
    patch_generate(monkeypatch, "<think>plan</think>Atsakymas [36].")
    result = raglib.answer.ask_answer_model("Kiek trunka tėvystės atostogos?", [make_passage()], VERSION, "model-x")
    assert result["answer"].strip() == "Atsakymas [36]."


def test_ask_answer_model_does_no_quote_work(monkeypatch):
    # an invented quote is left alone here; check_quotes deals with it later
    fake = patch_generate(monkeypatch, 'Atsakymas [36].\n[36] "Išgalvotas sakinys, kurio įstatyme nėra"')
    result = raglib.answer.ask_answer_model("Kiek trunka tėvystės atostogos?", [make_passage()], VERSION, "model-x")
    assert "quotes" not in result
    assert len(fake.models) == 1
    assert "Išgalvotas sakinys" in result["answer"]
    assert SENTENCE not in result["answer"]


def test_ask_answer_model_does_not_add_a_meaning_line_to_english_answers(monkeypatch):
    fake = patch_generate(monkeypatch, "Three months [36].")
    result = raglib.answer.ask_answer_model("How long is paternity leave?", [make_passage()], VERSION, "model-x")
    assert len(fake.models) == 1
    assert "not an official translation" not in result["answer"]


def test_ask_answer_model_gives_lithuanian_notice_for_lithuanian_question(monkeypatch):
    patch_generate(monkeypatch, f'Atsakymas [36].\n[36] "{SENTENCE}"')
    result = raglib.answer.ask_answer_model("Kiek trunka tėvystės atostogos?", [make_passage()], VERSION, "model-x")
    assert result["notice"] == config.NOT_LEGAL_ADVICE["lt"]


def test_ask_answer_model_gives_english_notice_for_english_question(monkeypatch):
    patch_generate(monkeypatch, "Three months [36].")
    result = raglib.answer.ask_answer_model("How long is paternity leave?", [make_passage()], VERSION, "model-x")
    assert result["language"] == "en"
    assert result["notice"] == config.NOT_LEGAL_ADVICE["en"]


def test_ask_answer_model_raises_for_empty_model_answer(monkeypatch):
    patch_generate(monkeypatch, "<think>only thoughts</think>   ")
    with pytest.raises(RuntimeError, match="empty"):
        raglib.answer.ask_answer_model("Kiek trunka tėvystės atostogos?", [make_passage()], VERSION, "model-x")


def test_answer_module_does_not_import_quotes():
    assert not hasattr(raglib.answer, "extract_quotes")
    assert not hasattr(raglib.answer, "add_fallback_quote")


# summary switch (issue #18)

def test_ask_answer_model_sends_the_summary_rule_by_default(monkeypatch):
    fake = patch_generate(monkeypatch, "Three months [36].")
    raglib.answer.ask_answer_model("How long is it?", [make_passage()], VERSION, "model-x")
    assert fake.systems == [config.SYSTEM_PROMPT]


def test_ask_answer_model_without_summary_leaves_the_summary_rule_out(monkeypatch):
    fake = patch_generate(monkeypatch, "Three months [36].")
    raglib.answer.ask_answer_model(
        "How long is it?", [make_passage()], VERSION, "model-x", use_summary=False
    )
    assert fake.systems == [config.SYSTEM_PROMPT_WITHOUT_SUMMARY]
