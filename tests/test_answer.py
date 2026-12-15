from __future__ import annotations

import json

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
    """Gives the replies in order; the last one is repeated."""

    def __init__(self, *texts):
        self.texts = list(texts)
        self.models = []
        self.systems = []
        self.prompts = []
        self.formats = []

    def __call__(self, prompt, system, answer_model, output_format=None):
        self.models.append(answer_model)
        self.systems.append(system)
        self.prompts.append(prompt)
        self.formats.append(output_format)
        text = self.texts[min(len(self.models), len(self.texts)) - 1]
        return {"response": text, "prompt_eval_count": 10, "eval_count": 5}


def json_reply(answer="Tris mėnesius [36].", found=True, articles=("36",), quotes=None, meaning=""):
    if quotes is None:
        quotes = [{"article": "36", "quote": SENTENCE}]
    return json.dumps(
        {
            "answer": answer,
            "found": found,
            "articles": list(articles),
            "quotes": quotes,
            "meaning": meaning,
        },
        ensure_ascii=False,
    )


def patch_generate(monkeypatch, *texts):
    fake = FakeGenerate(*texts)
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
    fake = patch_generate(monkeypatch, json_reply())
    result = raglib.answer.ask_answer_model("Kiek trunka tėvystės atostogos?", [make_passage()], VERSION, "model-x")
    assert fake.models == ["model-x"]
    assert fake.systems[0] == config.SYSTEM_PROMPT
    assert set(result) == {
        "answer", "language", "notice", "prompt", "used_passages", "ollama_response",
        "structured", "output_check",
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
    invented = [{"article": "36", "quote": "Išgalvotas sakinys, kurio įstatyme nėra"}]
    fake = patch_generate(monkeypatch, json_reply(quotes=invented))
    result = raglib.answer.ask_answer_model("Kiek trunka tėvystės atostogos?", [make_passage()], VERSION, "model-x")
    assert "quotes" not in result
    assert len(fake.models) == 1
    assert "Išgalvotas sakinys" in result["answer"]
    assert SENTENCE not in result["answer"]


def test_ask_answer_model_does_not_add_a_meaning_line_to_english_answers(monkeypatch):
    fake = patch_generate(monkeypatch, json_reply("Three months [36]."))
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
    fake = patch_generate(monkeypatch, json_reply("Three months [36]."))
    raglib.answer.ask_answer_model("How long is it?", [make_passage()], VERSION, "model-x")
    assert fake.systems == [config.SYSTEM_PROMPT]


def test_ask_answer_model_without_summary_leaves_the_summary_rule_out(monkeypatch):
    fake = patch_generate(monkeypatch, json_reply("Three months [36]."))
    raglib.answer.ask_answer_model(
        "How long is it?", [make_passage()], VERSION, "model-x", use_summary=False
    )
    assert fake.systems == [config.SYSTEM_PROMPT_WITHOUT_SUMMARY]



# structured output

def test_ask_answer_model_sends_the_json_schema(monkeypatch):
    fake = patch_generate(monkeypatch, json_reply())
    raglib.answer.ask_answer_model("Kiek trunka?", [make_passage()], VERSION, "model-x")
    schema = fake.formats[0]
    assert schema["type"] == "object"
    assert set(schema["required"]) == {"answer", "found", "articles", "quotes", "meaning"}


def test_schema_without_summary_has_no_meaning_field():
    schema = raglib.answer.answer_schema(use_summary=False)
    assert "meaning" not in schema["properties"]
    assert "meaning" not in schema["required"]


def test_json_reply_is_shown_as_answer_with_evidence(monkeypatch):
    patch_generate(monkeypatch, json_reply())
    result = raglib.answer.ask_answer_model("Kiek trunka?", [make_passage()], VERSION, "model-x")
    assert result["answer"] == (
        "Tris mėnesius [36].\n\nĮrodymai (citata iš įstatymo):\n"
        f'[36] "{SENTENCE}"'
    )
    assert result["structured"]["quotes"] == [{"article": "36", "quote": SENTENCE}]
    assert result["output_check"] == {
        "format": "json", "structured": True, "attempts": 1, "errors": [],
    }


def test_english_json_reply_shows_the_meaning_after_the_label(monkeypatch):
    patch_generate(monkeypatch, json_reply("Three months [36].", meaning="A father gets leave."))
    result = raglib.answer.ask_answer_model("How long is it?", [make_passage()], VERSION, "model-x")
    assert result["answer"].startswith("Three months [36].\n\nEvidence (quoted from the law):")
    assert result["answer"].endswith(f"{config.SUMMARY_LABEL} A father gets leave.")


def test_articles_missing_from_the_answer_text_are_listed(monkeypatch):
    patch_generate(monkeypatch, json_reply("Tris mėnesius.", articles=["36", "41"]))
    result = raglib.answer.ask_answer_model("Kiek trunka?", [make_passage()], VERSION, "model-x")
    assert "Straipsniai: [36], [41]" in result["answer"]


def test_broken_json_is_retried_once_with_a_note(monkeypatch):
    fake = patch_generate(monkeypatch, '{"answer": "Tris mėnes', json_reply())
    result = raglib.answer.ask_answer_model("Kiek trunka?", [make_passage()], VERSION, "model-x")
    assert len(fake.models) == 2
    assert "could not be used" in fake.prompts[1]
    assert "could not be used" not in result["prompt"]
    assert result["output_check"]["structured"] is True
    assert result["output_check"]["attempts"] == 2
    assert result["output_check"]["errors"][0].startswith("not valid JSON")
    assert result["ollama_response"]["eval_count"] == 10


def test_reply_still_broken_after_the_retry_keeps_the_answer_field(monkeypatch):
    fake = patch_generate(monkeypatch, '{"answer": "Tris mėnesius [36]", "found": tr')
    result = raglib.answer.ask_answer_model("Kiek trunka?", [make_passage()], VERSION, "model-x")
    assert len(fake.models) == config.ANSWER_ATTEMPTS
    assert result["answer"] == "Tris mėnesius [36]"
    assert result["structured"] is None
    assert result["output_check"]["structured"] is False


@pytest.mark.parametrize(
    "reply, reason",
    [
        ("[1, 2]", "not a JSON object"),
        ('{"answer": "", "found": true, "articles": [], "quotes": []}', '"answer"'),
        ('{"answer": "x", "found": "yes", "articles": [], "quotes": []}', '"found"'),
        ('{"answer": "x", "found": true, "articles": "36", "quotes": []}', '"articles"'),
        ('{"answer": "x", "found": true, "articles": [], "quotes": ["36"]}', "quote"),
    ],
)
def test_parse_structured_answer_rejects_replies_that_break_the_schema(reply, reason):
    with pytest.raises(ValueError, match=reason):
        raglib.answer.parse_structured_answer(reply, use_summary=True)


def test_parse_structured_answer_cleans_article_numbers_and_quote_marks():
    reply = json.dumps({
        "answer": "Taip [41].",
        "found": True,
        "articles": ["[41]", 41, "126 str."],
        "quotes": [{"article": "36 straipsnis", "quote": "„Tekstas iš įstatymo“"}],
        "meaning": f"{config.SUMMARY_LABEL} plain words",
    })
    parsed = raglib.answer.parse_structured_answer(reply, use_summary=True)
    assert parsed["articles"] == ["41", "126", "36"]
    assert parsed["quotes"] == [{"article": "36", "quote": "Tekstas iš įstatymo"}]
    assert parsed["meaning"] == "plain words"


def test_parse_structured_answer_ignores_thinking_and_code_fences():
    reply = "<think>plan</think>```json\n" + json_reply() + "\n```"
    parsed = raglib.answer.parse_structured_answer(reply, use_summary=True)
    assert parsed["answer"] == "Tris mėnesius [36]."


# RAG_STRUCTURED_OUTPUT=false: plain text, as before the JSON change

def test_text_mode_sends_no_schema_and_the_text_prompt(monkeypatch):
    fake = patch_generate(monkeypatch, f'Atsakymas [36].\n[36] "{SENTENCE}"')
    result = raglib.answer.ask_answer_model(
        "Kiek trunka?", [make_passage()], VERSION, "model-x", structured_output=False
    )
    assert fake.formats == [None]
    assert fake.systems == [config.TEXT_SYSTEM_PROMPT]
    assert result["answer"] == f'Atsakymas [36].\n[36] "{SENTENCE}"'
    assert result["structured"] is None
    assert result["output_check"]["format"] == "text"


def test_text_mode_without_summary_uses_the_text_prompt_without_summary(monkeypatch):
    fake = patch_generate(monkeypatch, "Three months [36].")
    raglib.answer.ask_answer_model(
        "How long?", [make_passage()], VERSION, "model-x",
        use_summary=False, structured_output=False,
    )
    assert fake.systems == [config.TEXT_SYSTEM_PROMPT_WITHOUT_SUMMARY]


def test_text_mode_makes_one_call_and_strips_thinking(monkeypatch):
    fake = patch_generate(monkeypatch, "<think>plan</think>Atsakymas [36].")
    result = raglib.answer.ask_answer_model(
        "Kiek trunka?", [make_passage()], VERSION, "model-x", structured_output=False
    )
    assert len(fake.models) == 1
    assert result["answer"] == "Atsakymas [36]."


def test_the_setting_chooses_the_mode_when_no_argument_is_given(monkeypatch):
    monkeypatch.setattr(config, "STRUCTURED_OUTPUT", False)
    fake = patch_generate(monkeypatch, "Atsakymas [36].")
    raglib.answer.ask_answer_model("Kiek trunka?", [make_passage()], VERSION, "model-x")
    assert fake.formats == [None]


def test_text_prompt_asks_for_the_evidence_section_and_the_meaning_label():
    assert "9. After the answer, always add an evidence section." in config.TEXT_SYSTEM_PROMPT
    assert config.SUMMARY_LABEL in config.TEXT_SUMMARY_RULE
    assert "JSON" not in config.TEXT_SYSTEM_PROMPT
