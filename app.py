"""Chat with the Lithuanian Labour Code in the browser.

Run it with:  streamlit run app.py

It uses the same pipeline as `python main.py ask`: search, rerank, answer,
quote check, number check, and one record in logs/qa_log.jsonl per question.
Unlike `chat`, it does not learn new keyword mappings, so questions asked here
do not change keyword_mapping.json (saved mappings are still used).
"""

from __future__ import annotations

import contextlib
import io
import re
import subprocess
import sys
from pathlib import Path

import streamlit as st

from raglib import config
from raglib.index import list_versions
from raglib.models import answer_model_names, full_model_name
from raglib.ollama_client import list_installed_models
from raglib.pipeline import ask_question, ensure_document_index, make_run_settings

if not st.runtime.exists():
    project_root = Path(__file__).resolve().parent
    raise SystemExit(
        subprocess.call(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(Path(__file__).resolve()),
                *sys.argv[1:],
            ],
            cwd=project_root,
        )
    )

STAGE_PATTERN = re.compile(r"Starting stage: (.+)$")
EXAMPLE_QUESTIONS = [
    "Koks yra maksimalus išbandymo terminas?",
    "Ar galima skirti pasyviai budėti septyniolikmetį darbuotoją?",
    "How long is paternity leave for a father?",
]


# --- loading, done once per session of the server ---

@st.cache_resource(show_spinner="Loading the search index...")
def load_index(embedding_model: str, document_language: str):
    with contextlib.redirect_stdout(io.StringIO()):
        return ensure_document_index(embedding_model, document_language)


@st.cache_data(ttl=60, show_spinner=False)
def installed_answer_models() -> list[str]:
    return answer_model_names(list_installed_models())


class StageReporter(io.TextIOBase):
    """Receives the pipeline's printed log lines and shows the current stage."""

    def __init__(self, status):
        self.status = status
        self.buffer = ""

    def write(self, text: str) -> int:
        self.buffer += text
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            match = STAGE_PATTERN.search(line)
            if match:
                self.status.update(label=match.group(1))
                self.status.write(match.group(1))
        return len(text)


# --- showing one result ---

def as_markdown(text: str) -> str:
    """Keep the answer's line breaks; Markdown would join single lines."""
    return text.replace("\n", "  \n")


def show_quotes(record: dict) -> None:
    if not record.get("quotes"):
        st.write("No quote.")
        return
    for quote in record["quotes"]:
        mark = "✅ verified" if quote["verified"] else "❌ NOT VERIFIED"
        added = " · added by program" if quote["added_by_program"] else ""
        st.markdown(f"**[{quote['article']}]** {mark}{added}")
        st.caption(quote["quote"])


def show_number_check(record: dict) -> None:
    check = record.get("number_check")
    if not check:
        return
    if not check["ok"]:
        st.warning(
            "Numbers not found in the cited articles: "
            + ", ".join(check["unsupported"])
            + ". Check them against the quoted law."
        )
    elif check["numbers"]:
        st.caption("Number check: ok (" + ", ".join(check["numbers"]) + ")")


def score_text(item: dict) -> str:
    parts = [f"score {item['score']:.3f}"]
    for name in ("embedding_score", "lexical_score", "cross_encoder_score"):
        value = item.get(name)
        if value is not None:
            parts.append(f"{name.removesuffix('_score').replace('_', ' ')} {value:.3f}")
    if item.get("used_in_prompt") is False:
        parts.append("not in prompt")
    return " · ".join(parts)


def show_passages(record: dict) -> None:
    for rank, item in enumerate(record.get("retrieved", []), start=1):
        st.markdown(f"**{rank}. Article {item['article']}** – {item.get('title', '')}")
        st.caption(score_text(item))
        st.text(item["text"])


def show_details(record: dict) -> None:
    lines = [
        f"Law version: {record['version']['valid_from']} to "
        f"{record['version'].get('valid_to') or '?'}",
        "Search queries: " + " | ".join(record.get("retrieval_queries", [])),
    ]
    if "models" in record:
        lines.append(
            f"Models: answer {record['models']['answer']}, "
            f"embedding {record['models']['embedding']}"
        )
    if "elapsed_seconds" in record:
        tokens = record.get("tokens", {})
        lines.append(
            f"Time: {record['elapsed_seconds']} s · tokens: prompt "
            f"{tokens.get('prompt', 0)}, answer {tokens.get('answer', 0)}"
        )
    output_check = record.get("output_check")
    if output_check:
        lines.append(
            f"Answer format: {output_check.get('format')} "
            f"(attempts {output_check.get('attempts')}"
            + (f", errors: {'; '.join(output_check['errors'])}" if output_check.get("errors") else "")
            + ")"
        )
    st.text("\n".join(lines))


def show_result(record: dict) -> None:
    if record.get("retrieve_only"):
        st.markdown("_Retrieve-only mode: no answer was generated._")
    else:
        st.markdown(as_markdown(record["answer"]))
        show_number_check(record)
        st.caption(record["notice"])
        with st.expander("Quote check"):
            show_quotes(record)
    passages = record.get("retrieved", [])
    with st.expander(f"Retrieved passages ({len(passages)})"):
        show_passages(record)
    with st.expander("Run details"):
        show_details(record)


# --- page ---

st.set_page_config(page_title="Lithuanian Labour Code assistant", page_icon="⚖️", layout="wide")
st.title("Lithuanian Labour Code assistant")
st.caption(
    "Ask in Lithuanian or English. Answers come only from the Labour Code and "
    "quote the law. This is general information, not legal advice."
)

with st.sidebar:
    st.header("Settings")
    try:
        models = installed_answer_models()
    except Exception as error:  # Ollama not running
        st.error(f"Cannot reach Ollama: {error}")
        st.stop()
    if not models:
        st.error("No answer model is installed in Ollama.")
        st.stop()

    default_model = full_model_name(config.ANSWER_MODEL)
    full_names = [full_model_name(name) for name in models]
    answer_model = st.selectbox(
        "Answer model",
        full_names,
        index=full_names.index(default_model) if default_model in full_names else 0,
    )
    document_language = st.radio(
        "Law text",
        ["lt", "en"],
        index=0 if config.DOCUMENT_LANGUAGE == "lt" else 1,
        format_func=lambda code: "Lithuanian (official)" if code == "lt" else "English translation",
        horizontal=True,
    )

    try:
        metadata, embeddings = load_index(full_model_name(config.EMBEDDING_MODEL), document_language)
    except Exception as error:
        st.error(f"The search index could not be loaded: {error}")
        st.stop()

    versions = list_versions(metadata)
    version_labels = ["Newest"] + [
        f"{info['valid_from']} to {info['valid_to'] or '?'}" for info in versions
    ]
    version_choice = st.selectbox("Law version", version_labels)
    valid_from = None
    if version_choice != "Newest":
        valid_from = versions[version_labels.index(version_choice) - 1]["valid_from"]

    st.subheader("Pipeline")
    structured_output = st.toggle("JSON answers", value=config.STRUCTURED_OUTPUT)
    use_cross_encoder = st.toggle("Cross-encoder reranking", value=config.USE_CROSS_ENCODER)
    use_keyword_bonus = st.toggle("Lexical-score bonus", value=config.USE_KEYWORD_BONUS)
    use_word_list = st.toggle("English → Lithuanian word list", value=config.USE_WORD_LIST)
    use_summary = st.toggle("Plain-English meaning line", value=config.USE_SUMMARY)
    retrieve_only = st.toggle("Retrieve only (no answer)", value=False)

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["text"])
        else:
            show_result(message["record"])

question = st.chat_input("Ask about Lithuanian labour law...")
if question is None:
    question = st.session_state.pop("pending_question", None)

if not st.session_state.messages and not question:
    st.markdown("**Try for example:**")
    columns = st.columns(len(EXAMPLE_QUESTIONS))
    for column, example in zip(columns, EXAMPLE_QUESTIONS):
        if column.button(example, use_container_width=True):
            st.session_state.pending_question = example
            st.rerun()

if question:
    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        run_settings = make_run_settings(
            answer_model=answer_model,
            valid_from=valid_from,
            use_word_list=use_word_list,
            use_keyword_bonus=use_keyword_bonus,
            use_cross_encoder=use_cross_encoder,
            document_language=document_language,
            use_summary=use_summary,
        )
        # The JSON switch is read from config by the answer step (one user, local app).
        config.STRUCTURED_OUTPUT = structured_output
        status = st.status("Searching the Labour Code...", expanded=False)
        try:
            with contextlib.redirect_stdout(StageReporter(status)):
                record = ask_question(
                    question,
                    run_settings,
                    metadata,
                    embeddings,
                    mode="ui",
                    retrieve_only=retrieve_only,
                )
        except Exception as error:
            status.update(label="Failed", state="error")
            st.error(f"{type(error).__name__}: {error}")
            st.stop()
        status.update(label="Done", state="complete")
        show_result(record)

    st.session_state.messages.append({"role": "assistant", "record": record})
