# Lithuanian Labour Code RAG

This is a local question-answering program for the Lithuanian Labour Code (Nr. XII-2603). The law itself is in Lithuanian. We can ask in English or in Lithuanian and the answer comes back in the language of the question. Everything runs on our own computer through [Ollama](https://ollama.com/). This is a university course project, so it is a prototype and not a legal service.

## Features

| Name | Purpose | Description |
|---|---|---|
| Lithuanian and English questions | Help users find information in the Labour Code. | Accepts questions in English or Lithuanian and responds in the detected question language using the selected language's law documents. |
| Law document indexing | Make law text searchable. | Reads supported DOCX and PDF sources, identifies versions and articles, splits articles into passages, creates embeddings with Ollama, and saves an index. |
| Version-aware search | Retrieve rules from the relevant version of the Code. | Lists available versions, uses the newest by default, and supports selecting an older version without mixing passages across versions. |
| Local model selection | Let users choose the models used for answers and retrieval. | Uses Ollama models available on the local machine; checks model availability and capabilities and supports menu, CLI, and environment configuration. |
| Ask and chat | Answer one question or handle several in a session. | `ask` processes one question; `chat` keeps prompting until the user exits. Answers are based on retrieved excerpts, not outside knowledge. |
| Evidence quotes and verification | Show the legal text supporting an answer. | Checks quoted text against retrieved passages, marks quotes as verified or unverified, and can add an exact quote from a cited article if needed. |
| English plain-language summary | Explain cited Lithuanian legal text to English readers. | Adds a configurable-length “Meaning (not an official translation)” line to English answers; can be disabled. |
| Search enhancements | Improve retrieval when questions use different wording from the Code. | Supports saved legal-term mappings, optional English-to-Lithuanian term expansion, a word-overlap score bonus, and cross-encoder reranking. |
| Keyword mapping | Map everyday phrases to formal labour-law terms. | Extracts and stores bilingual mappings from text; supports single-item and parallel batch processing, and applies matching mappings to `ask` and `chat` questions before retrieval. |
| Example questions | Run the configured example set. | Answers the sample questions, compares retrieved and expected articles, and saves the results. |
| Summary comparison | Compare English answers with and without summaries. | Runs the English examples in both modes and reports answer and summary measurements. |
| Retrieval evaluation | Inspect retrieval without generating answers. | Tests retrieval against the examples and reports retrieved articles and hit totals. |
| Project information commands | Inspect the available sources and local models. | `versions` lists law versions; `models` lists installed Ollama models and their answer or embedding capabilities. |
| Run records and logs | Keep outputs for review and evaluation. | Saves question records, retrieval details, models and settings, quote checks, timing, token counts, and evaluation results under `logs/`. |
| Configurable operation | Adapt the application to a local setup. | Supports environment-variable and `.env` configuration for models, document language, retrieval behavior, timeouts, context limits, and summary settings. |

## Architecture

This page follows the execution paths that start in `main.py`. The application
uses a local retrieval-augmented generation (RAG) pipeline: it searches indexed
Labour Code passages, asks a local Ollama model to answer from those passages,
checks the answer's legal quotes, and saves a record of the run.

### 1. Process startup and dispatch

`main.py` calls `main()` when run as a script.

1. **Read command-line arguments.** `main()` uses the supplied `argv`, or the
   process arguments when none are supplied.
2. **Check the configured Ollama models.** Before either interactive or CLI
   operation, `check_required_models()` contacts Ollama, lists installed
   models, and checks that the configured embedding and answer models have the
   required capabilities. A recognized configuration or connection error is
   printed to standard error and the process exits with status 1.
3. **Choose the execution mode.**
   - With arguments, `main()` passes them to `raglib.command.run()`. The CLI
     parser selects a command and its handler. Expected command errors are
     printed to standard error and return status 1.
   - Without arguments, `main()` enters `main_process()` and opens the
     interactive menu.

The model check happens before command dispatch, including for informational
commands. The interactive path calls `install_requirements()` from
`main_process()` before displaying the menu; CLI commands do not call this
installer and expect their runtime dependencies to be installed already.

### 2. Interactive menu

The menu is a user interface over the same command handlers as the CLI.

1. Install runtime dependencies from `requirements.txt`.
2. Start with the configured answer and embedding models.
3. Ask the user to select Lithuanian (`lt`) or English (`en`) source documents.
4. Call `ensure_document_index()` for the selected language and embedding
   model. A current index is loaded; a missing or outdated one is built and
   then loaded.
5. Show the menu and wait up to `RAG_WAITING_TIME` seconds for a choice.
   Inactivity exits the menu.
6. Dispatch the selected action:
   - **Choose models:** list installed models with the needed capability.
   - **Build index:** explicitly rebuild the index for the selected language
     and embedding model.
   - **Ask a question:** collect a question and call the `ask` command handler.
   - **Append keyword mappings in batch:** collect a count and input texts,
     then call the batch mapping handler.
   - **Run example questions:** call the examples handler.
   - **Exit:** end the menu.

The menu catches the application's expected input and runtime errors, displays
them, and returns to the menu.

### 3. Configuration and run settings

`raglib.config` loads `.env` values and provides defaults for document and index
folders, models, language, retrieval options, timeouts, and answer generation.
For each command, `make_run_settings()` combines CLI options with those
defaults. Model names are normalized, and commands that need an answer model
or embedding model check the selected models against Ollama's installed
capabilities.

Document language and answer language are separate: document language chooses
which source files and index to use; answer language is detected from the
question.

### 4. Building and checking the search index

The `build-index` command runs the four numbered stages in
`raglib.pipeline.build_search_index()`.

1. **Read law files.** `raglib.ingest` selects supported `.docx` or `.pdf`
   sources for the chosen document language and extracts paragraphs. It
   normalizes text, joins PDF lines, and preserves superscript article-number
   digits where present.
2. **Identify versions and articles.** `raglib.articles` reads the version
   dates, removes amendment notes and non-Code sections, and groups the
   remaining text into numbered articles with titles. Article numbers such as
   `72¹` are kept intact.
3. **Split into passages.** `raglib.chunking` keeps short articles together
   and splits long ones at paragraph or sentence boundaries. Each passage
   retains its article, source, and version metadata.
4. **Embed passages.** `raglib.ollama_client` sends passage texts to the
   selected Ollama embedding model and returns normalized vectors.
5. **Save the index.** `raglib.index` saves vectors to `embeddings.npy` and
   metadata to `index.json` in an embedding-model-specific folder. Metadata
   includes source versions, passage information, settings, and SHA-256
   fingerprints of the source files.

Before a question is answered, `ensure_document_index()` loads the matching
language/model index and checks it. It reports an error if files have changed,
been added or removed, if the chunk-size setting differs, or if the stored
metadata and vectors do not match. The interactive startup path builds the
index when it is missing or stale, then loads and checks it again.

### 5. One-question answering pipeline

`ask` and each question in `chat` call
`raglib.pipeline.ask_question()`. The numbered stages are written to the run
log.

1. **Prepare the query.** For `ask` and `chat`, the answer model extracts
   possible legal-term mappings from the question. Valid new mappings are
   appended to `keyword_mapping.json`, duplicate original queries are removed,
   and any existing matching mappings are applied to the retrieval query.
   The original wording remains the question given to the answer model and
   saved in the record. `ask --retrieve-only` skips model-based mapping
   extraction and only applies saved mappings. Other workflows, such as
   examples and retrieval evaluation, also skip this mapping-extraction step.
2. **Select the law version and search.** `raglib.search` selects the version
   requested with `--valid-from`, or the newest indexed version by default.
   It embeds the query (and any configured variants), scores only passages
   from that version by cosine similarity, and returns the top passages.
   Optional settings expand English terms into Lithuanian keywords and add a
   lexical-score bonus. Cross-encoder reranking is enabled by default and can
   be disabled per command or through configuration.
3. **Handle low-confidence retrieval.** If the best embedding similarity is
   below `RAG_MIN_VECTOR_SIMILARITY`, the pipeline skips answer generation and
   returns a language-appropriate no-relevant-passage response asking for a
   more specific question.
4. **Generate an answer.** Otherwise, `raglib.answer` detects the question
   language, builds a prompt containing the selected version and retrieved
   excerpts, and respects the configured prompt-size limit. The answer model
   is instructed to rely only on those excerpts, cite articles, copy evidence
   exactly, and state when the excerpts do not answer the question. English
   answers include the plain-language summary instruction unless summaries
   are disabled. The model replies with JSON that Ollama constrains to a
   schema (see "Structured answers" below); a reply that breaks the schema is
   retried once.
5. **Check quotes and numbers and complete the response.** `raglib.quotes`
   checks citations and quotes against the passages actually used in the
   prompt. If no quote verifies, it can append an exact quote from a cited
   retrieved article. English answers can receive a missing summary line. If
   no verified quote establishes an answer, the response can ask the user to
   clarify the question. `raglib.numbers` then checks that every number in the
   answer appears in a cited article, and adds a warning when one does not.
   A general-information, not-legal-advice notice is included.
6. **Create and save the record.** The pipeline records the original question,
   detected language, selected law version, search queries and settings,
   retrieved passages and whether they were used in the prompt, answer,
   quote-check results, models, summary status, elapsed time, token counts,
   and output statistics. `raglib.log` appends one JSON object per line to
   `logs/qa_log.jsonl`. The command handler prints the answer, sources, quote
   checks, notice, and run statistics.

### 6. Other command workflows

All commands are registered in `raglib.command.build_parser()`.

| Command | Execution flow |
|---|---|
| `build-index` | Validate the selected embedding model and run the index-building stages. |
| `ask` | Ensure an index is available, process one question through the answering pipeline, and print the result. |
| `chat` | Ensure an index once, then process each entered question through the answering pipeline until the user exits. |
| `examples` | Load the example questions and index, process each question, compare retrieved articles with expected articles, print a summary, and save a timestamped results file. |
| `compare-summary` | Process English examples twice (summary off, then on), compare answer and summary measurements, and save the comparison results. |
| `retrieve` | Search for example questions without calling the answer model; report retrieved articles and hit totals, and save results. |
| `keyword-mapping` | Ask the answer model to extract mappings from one input, validate and append new rows, and deduplicate the mapping file. |
| `keyword-mappings` | Extract mappings from multiple inputs concurrently (up to four workers), report progress, append new rows, and deduplicate the mapping file. |
| `versions` | List indexed law versions, or read the source documents to list versions if no index exists. |
| `models` | List installed Ollama models that support answering or embedding. |

### 7. Main modules and persisted data

- `main.py` handles startup, model checks, menu input, and dispatch.
- `raglib.command` defines CLI arguments, validates run settings, calls
  workflows, and formats command output.
- `raglib.pipeline` coordinates numbered index and answer stages, plus example
  and evaluation workflows.
- `raglib.ingest`, `raglib.articles`, and `raglib.chunking` turn source files
  into versioned passages.
- `raglib.index` and `raglib.ollama_client` store and load vectors and metadata
  and communicate with the local Ollama service.
- `raglib.search` retrieves and ranks passages; `raglib.cross_encoder` provides
  optional second-stage reranking.
- `raglib.keyword_mapping` extracts, stores, deduplicates, and applies legal
  term mappings.
- `raglib.answer`, `raglib.quotes`, and `raglib.summary` generate and check the
  user-facing answer.
- `raglib.log` writes run logs, question records, and timestamped result files.

Indexes are stored under `index/`, separated by embedding model and document
language. Keyword mappings are stored in `keyword_mapping.json`. Run-stage
messages go to `logs/run_log.txt`; question records go to
`logs/qa_log.jsonl`; example and evaluation commands write timestamped JSON
files under `logs/`.

## Requirements

- Python 3.11 or newer
- [Ollama](https://ollama.com/) installed and running (`http://localhost:11434`)
- Internet only for the first dependency and model downloads
- Enough memory for `gemma4:12b` (we tested it on a MacBook Air M4 with 24 GB)

## Setup

Run these in the project root. Use the commands for your system.

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e ".[dev]"
```

When started without a CLI command, the program installs the runtime
dependencies from `requirements.txt` before opening the interactive menu.
CLI commands assume the runtime dependencies are already installed.

**Models (both systems)**

The application requires these two Ollama models by default:

- `gemma4:12b` - writes the answers and must support completion.
- `qwen3-embedding:0.6b` - creates the search embeddings and must support embedding.

```bash
ollama pull gemma4:12b
ollama pull qwen3-embedding:0.6b
```

To compare other models, pull them too, for example `ollama pull qwen3:4b` for the answer model or `ollama pull bge-m3` for the embedding model. Check what is installed with `ollama list`.

At startup, the program checks that Ollama is reachable at `OLLAMA_URL` and
that the configured answer and embedding models are installed with the required
capabilities. If a check fails, it prints the corresponding `ollama pull`
command and exits before opening the menu or running a command. The configured
model names can be changed with `ANSWER_MODEL` and `EMBEDDING_MODEL`.

## Usage

Run from the project root with the virtual environment active. Build the index first (once per embedding model, and again after changing `docs/`).

```bash
python main.py build-index        # read docs/ and build the index
python main.py versions           # law versions found (newest is marked)
python main.py models             # installed Ollama models

python main.py ask "How long is paternity leave for a father?"
python main.py ask --retrieve-only "How long is paternity leave for a father?"
python main.py ask "Koks yra maksimalus išbandymo terminas?"
python main.py chat               # several questions in a row
python main.py examples           # run examples/questions.json, save results
python main.py compare-summary    # the same 15 English questions, without then with the summary
python main.py retrieve           # search only, no answer model, hit@20 per language
python main.py keyword-mappings "I was fired" "I quit" "no longer available" --count 3 --answer-model gemma4:12b

python main.py ask --valid-from 2026-06-07 "How long is paternity leave?"
python main.py ask --no-summary "How long is paternity leave for a father?"
python main.py retrieve --word-list --keyword-bonus
python -m pytest -q               # tests, no Ollama needed
```

Set `RAG_RETRIEVE_ONLY=true` in the environment or `.env` to make `ask`
retrieve and rerank without generating an answer by default. It is false by
default; `--retrieve-only` enables the behavior for an individual command.

`python main.py` without a command opens a menu. Option 1 chooses the models.

### Web chat (Streamlit)

The same pipeline can be used from a chat page in the browser. Install the UI
extra once, then run `app.py` from VS Code with **Run Without Debugging**
(Ctrl+F5), or start it from the project root in a terminal. The app launches
Streamlit using the selected Python interpreter. Ollama must be running and the
index built.

```bash
pip install -e ".[ui]"
python app.py
```

The page opens at http://localhost:8501 and runs fully locally. Each answer
shows the answer text with its evidence and meaning line, a warning when the
number check fails, and three expandable parts: the quote check (verified or
not), the retrieved passages with their embedding, lexical and cross-encoder
scores, and run details (law version, search queries, models, time, tokens,
answer format). The sidebar chooses the answer model, the law text (Lithuanian
or the English translation), the law version, and switches for JSON answers,
reranking, the lexical bonus, the word list, the meaning line and retrieve-only
mode. The current pipeline stage is shown while an answer is being made.

Questions asked on the page are saved to `logs/qa_log.jsonl` with mode `ui`.
Unlike `chat`, the page does not learn new keyword mappings, so it does not
change `keyword_mapping.json`; mappings already saved are still used.

### Choosing models (issue #19)

| | Answer model | Embedding model |
|---|---|---|
| Default | `gemma4:12b` | `qwen3-embedding:0.6b` |
| Menu | option 1, numbered list of installed models | same |
| Flag | `--answer-model` | `--embedding-model` |
| Env variable | `ANSWER_MODEL` | `EMBEDDING_MODEL` |

Example: `python main.py ask --answer-model qwen3:4b --embedding-model bge-m3 "..."`

- A model name without a tag gets `:latest`.
- A model that is not installed is refused, and the program prints the `ollama pull` command.
- Each embedding model has its own index in `index/<model>/`. Build it once per embedding model: `python main.py build-index --embedding-model bge-m3`.
- The Qwen3 query instruction is used only for Qwen3 embedding models. Other models get the plain question.
- Every record in `logs/qa_log.jsonl` and every saved file names both models. There is no benchmark command. We compare runs later from the logs.

### Keyword mappings

`keyword_mapping.json` contains `original_query`, `translated_query`,
`keyword_mapped_en`, and `keyword_mapped_lt`.
For Lithuanian queries, `translated_query` is English; English queries copy the
original text. Both mapped legal terms are used as search-query variants.

- Menu option 4 sends the entered text to the configured answer model.
- Batch menu option 4 asks for a count, then for `Input 1`, `Input 2`, and so on.
- Batch extraction runs through a pool of up to four model workers.
- Batch workers print when they start and finish an input.
- Normal `ask` and `chat` queries run mapping extraction before retrieval, using the selected answer model.
- CLI: `python main.py keyword-mappings "I was fired without notice" --answer-model gemma4:12b`
- The answer model extracts original phrases and formal labour-law terms, then the program appends valid, deduplicated JSON rows.
- After batch and normal question mapping, duplicate `original_query` rows are removed. The lowest JSON-list position wins, and removed duplicates are printed and written with `write_to_log`.
- When an `ask` or `chat` query is processed, the JSON file is searched after deduplication. Matching `original_query` or `translated_query` text is replaced by `keyword_mapped_en` for English questions or `keyword_mapped_lt` for Lithuanian questions. The adjusted legal query is used for retrieval, while the original question is retained for the answer prompt and log record.
- Gemma 4 is suitable for this JSON extraction task. The program does not require an embedding model in mapping mode.

### Summary (issue #18)

For an English answer we add one summary line after the quote. The line starts with
`Meaning (not an official translation):` and explains the quoted law in simple
everyday English for someone with no legal knowledge. We keep it to 15 to 60 words,
which is short enough to read quickly but usually long enough to explain the rule.
Lithuanian answers have no summary for now.

- The summary is on by default. We switch it off with `--no-summary` (`ask`, `chat`,
  `examples`) or with `RAG_USE_SUMMARY=false`. In that case the answer model is not
  asked for the line and the quote check does not add one.
- We check the length but never force it. Every answer prints a line such as
  `Summary: 34 words, ok (limit 15-60 words)`, and the record in
  `logs/qa_log.jsonl` stores `summary` with `words` and `status`. The status is `ok`,
  `too short`, `too long`, `missing`, `no quote` (a "not found" answer has nothing to
  explain), `not needed` (Lithuanian answer) or `off`. The `examples` table shows the
  same numbers.
- For `python main.py compare-summary` we ask the 15 English example questions twice,
  first without and then with the summary. The command prints a table with the right
  article cited, answer words, summary words and status, and time for each question,
  and adds totals below it. It saves both answers and the totals to
  `logs/summary_comparison_<time>.json`. Like `examples`, it skips the keyword
  mapping step, so both runs search in the same way.

### Settings

All settings are in `raglib/config.py`. Each one can be set with an environment variable or a `.env` file.

| Setting | Env variable | Default |
|---|---|---|
| Ollama address | `OLLAMA_URL` | `http://localhost:11434` |
| Indexed document language | `RAG_DOCUMENT_LANGUAGE` | `lt` |
| Answer model | `ANSWER_MODEL` | `gemma4:12b` |
| Embedding model | `EMBEDDING_MODEL` | `qwen3-embedding:0.6b` |
| Ollama connection timeout (seconds) | `OLLAMA_CONNECT_TIMEOUT` | 10 |
| Ollama response/read timeout (seconds) | `OLLAMA_READ_TIMEOUT` | 600 |
| Interactive menu inactivity timeout (seconds) | `RAG_WAITING_TIME` | 60 |
| Passages returned | `RAG_TOP_K` | 20 |
| Minimum top cosine similarity for relevant retrieval | `RAG_MIN_VECTOR_SIMILARITY` | 0.55 |
| Cross-encoder reranking | `RAG_USE_CROSS_ENCODER` | true |
| Cross-encoder model | `RAG_CROSS_ENCODER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Embedding candidates reranked by cross-encoder | `RAG_CROSS_ENCODER_CANDIDATES` | 20 |
| Max passage size (characters) | `RAG_CHUNK_CHARS` | 1800 |
| Max excerpt text in the prompt (characters) | `RAG_MAX_CONTEXT_CHARS` | 12000 |
| Temperature | `OLLAMA_TEMPERATURE` | 0.1 |
| Top-p | `OLLAMA_TOP_P` | 0.9 |
| Seed | `OLLAMA_SEED` | 42 |
| Context window (set explicitly so text is not cut off) | `OLLAMA_NUM_CTX` | 8192 |
| Max answer tokens | `OLLAMA_NUM_PREDICT` | 1000 |
| JSON answers (false = plain-text answers, as before) | `RAG_STRUCTURED_OUTPUT` | true |
| Answer model replies before plain text is accepted (first try + retries) | `RAG_ANSWER_ATTEMPTS` | 2 |
| Thinking/reasoning mode | `think: false` in Ollama requests | disabled |
| Embedding batch size | `RAG_EMBED_BATCH_SIZE` | 16 |
| Law version (empty = newest) | `RAG_LAW_VALID_FROM` | none |
| Word list | `RAG_USE_WORD_LIST` | false |
| Lexical-score bonus | `RAG_USE_KEYWORD_BONUS` | true |
| Bonus weight | `RAG_KEYWORD_WEIGHT` | 0.25 |
| Frequency/distance balance | `RAG_LEXICAL_GAMMA` | 0.5 |
| Retrieve-only `ask` mode | `RAG_RETRIEVE_ONLY` | false |
| Plain-English summary for English answers | `RAG_USE_SUMMARY` | true |
| Summary length limits (words) | `RAG_SUMMARY_MIN_WORDS`, `RAG_SUMMARY_MAX_WORDS` | 15, 60 |

Cross-encoder reranking is enabled by default. Disable it for a command with
`--no-cross-encoder`, or set `RAG_USE_CROSS_ENCODER=false` in `.env`.

### Baseline and optional search changes

The baseline is plain embedding search. We can switch on two changes separately, in the settings or per run:

| Change | Flag | What it does |
|---|---|---|
| Word list | `--word-list` | adds Lithuanian keywords for English legal terms and searches with both queries |
| Lexical-score bonus | `--keyword-bonus` | adds `RAG_KEYWORD_WEIGHT * (gamma * frequency + (1 - gamma) * distance)` to the cosine score |

Frequency averages `log(1 + term_count) / log(1 + total_query_term_count)` over
the unique query content-word stems; missing terms count as zero. Distance is
the inverse of one plus the average nearest token-position distance for keyword
pairs present in the passage. `RAG_LEXICAL_GAMMA` (from 0 to 1) controls the
balance: 1 uses frequency only, while 0 uses distance only.

The word list is off by default. The lexical-score bonus is on by default and can
be disabled with `RAG_USE_KEYWORD_BONUS=false`. Each record stores the settings
and the real search queries.

## Data

All raw `.docx` and `.pdf` source files are kept directly in `docs/`.

| File in `docs/` | Version | Source |
|---|---|---|
| `AR_2026-11-01.pdf` | 2026-11-01 to 2026-12-31 (newest, includes amending law XV-1058) | [Seimas legal register](https://e-seimas.lrs.lt/portal/legalAct/lt/TAD/10c6bfd07bd511e6a0f68fd135e6f40c/pKEWaaDDLH) |
| `darbo_kodeksas_etar_2026-06-07_iki_2026-10-31.docx` | 2026-06-07 to 2026-10-31 | [TAR register](https://www.e-tar.lt/portal/lt/legalAct/f6d686707e7011e6b969d7ae07280e89/asr), [Word export](https://www.e-tar.lt/rs/actualedition/f6d686707e7011e6b969d7ae07280e89/jlrUauipfr/format/MSO2010_DOCX/) |
| `Lithuanian_Labour_Code_EN.docx` | English consolidated translation, from 2027-01-01 | Team's unofficial English translation |
| `darbo_kodeksas_261101.docx` | Amending law XV-1058 | Reference only; not used as an indexed Labour Code |

Before the menu or questions, select LT or EN. LT indexing reads the two official
Lithuanian sources. EN indexing reads the English DOCX. The amending law is
excluded by the language-specific source selector. LT and EN indices are cached separately.

To use a new version, put the `.docx` or `.pdf` in `docs/` and run `build-index`. If `docs/` changes, the program asks for a rebuild.


## Training, Validation and Evaluation

This project does not train or fine-tune a language model. It uses
pretrained Ollama models for embedding generation and answer generation.

The Labour Code documents are the knowledge source of the RAG system.
They are processed, split into passages, converted into embeddings,
and stored in a searchable index. They are not used to train the
language model.

### Evaluation questions

The file `examples/questions.json` contains 19 predefined questions:
15 in English and 4 in Lithuanian.

These questions are evaluation data, not training data. They are
used to assess whether the retrieval system finds the expected
Labour Code articles and whether the system produces relevant answers.

Each question includes an expected article number, where applicable.
The question about annual car tax is intentionally included as a
negative example because this topic is not covered by the Labour Code.

### Evaluation methodology

The same predefined questions are used to compare retrieval
configurations under consistent conditions.

The baseline uses plain embedding search. An alternative
configuration enables a Lithuanian legal-term word list and
a word-overlap score bonus.

Retrieval results are evaluated by checking whether the expected
article appears among the top 5 retrieved articles (Hit@5).
Questions that are not covered by the Labour Code are excluded
from Hit@5 calculations.

The system also records retrieval results, model settings,
and answer outputs for further inspection and error analysis.

The evaluation questions are not used to train or fine-tune
the language model.

## Measured retrieval

We re-measured retrieval only on 2026-11-03 with the current code, `qwen3-embedding:0.6b` and top 5. A hit means the expected article is among the 5 retrieved articles. The "not in the Code" question is not counted.
Retrieval JSON also reports Precision@K, Recall@K and MRR@K by language and overall.

On the 19 development questions in `examples/questions.json`:

| Search | English | Lithuanian |
|---|---|---|
| Plain embedding (baseline) | 7/14 | 3/4 |
| Word list + word-overlap bonus | 8/14 | 4/4 |

Earlier check on 14 other questions (7 English, 7 Lithuanian), not re-measured:

| Search | Hits |
|---|---|
| Plain embedding (baseline) | 9/14 |
| Word list + word-overlap bonus | 8/14 |
| Word list alone | 7/14 |
| English questions alone (10), baseline and word list | 6/10 |

The optional changes help a little on the 19 questions but not in the earlier check. So the baseline stays the default.

## How it works in detail

| Step | File | What happens |
|---|---|---|
| Read | `ingest.py` | `.docx` paragraph by paragraph, `.pdf` line by line (PyMuPDF). PDF line wraps are joined and page numbers dropped. Superscripts become `¹`. Text is normalised to Unicode NFC. |
| Clean and split | `articles.py` | The approval law before `DARBO KODEKSAS` is skipped. Amendment notes, part / chapter / section headings, the annex and the final `Pakeitimai:` list are removed. Each `N straipsnis. Title` starts an article. |
| Passages | `chunking.py` | Short articles stay whole. Long ones split at paragraph, then sentence boundaries. Each passage repeats the article number and title. |
| Index | `index.py`, `ollama_client.py` | Passages are embedded without an instruction, vectors are L2-normalised and saved to `embeddings.npy`, metadata to `index.json`. A SHA-256 fingerprint detects changed files. |
| Search | `search.py` | The question is embedded (with the Qwen3 instruction only for Qwen3 models) and compared with the passages of one version. |
| Answer | `answer.py` | The prompt has only the excerpts, article numbers, version and question. The model must use no outside knowledge, say when the excerpts do not answer, and add an evidence quote. `num_ctx` and `seed` are fixed. |
| Quote check | `quotes.py` | Each quote from the JSON reply is checked against the retrieved text, ignoring spaces and line breaks. If no quote is verified, one exact sentence from the cited article is added (marked "added by program"). |
| Number check | `numbers.py` | Every number in the answer, in digits or words, must appear in a cited article or in the question. Otherwise a warning is added to the answer. |
| Log | `log.py` | One JSON line per question: question, version, passages and scores, settings, both models, answer, quote checks, time and token counts. |

**Structured answers.** The answer model gets a JSON schema through Ollama's
`format` option and replies with

```json
{"answer": "...", "found": true, "articles": ["36"],
 "quotes": [{"article": "36", "quote": "exact Lithuanian sentence"}],
 "meaning": "plain-English line (English answers only)"}
```

The program checks the reply (types, non-empty answer, article numbers) and
builds the printed text from it: the answer, the evidence quotes, and for
English the `Meaning (not an official translation):` line. Because the format
is fixed, thinking text, half-written evidence sections and quotes that contain
quotation marks no longer break the parsing. A reply that is not valid JSON
(for example cut off by `OLLAMA_NUM_PREDICT`) is asked for again once, with a
note saying what was wrong. If it still fails, the `answer` field is kept when
it can be read, and the record shows `output_check.structured: false`.
`"found": false` means no fallback quote is added.

Set `RAG_STRUCTURED_OUTPUT=false` (in the environment or `.env`) to go back to
plain-text answers: the earlier prompt (rules 9 and 11 ask for an
`Evidence (quoted from the law):` section and a `Meaning` line), one call with
no schema and no retry, and quotes read from the text. The number check runs
in both modes. Each record stores the choice in `settings.structured_output`.

**Number check.** Small models sometimes change a number while copying it, for
example writing 16 where the law says "aštuoniolikos" (18). `raglib.numbers`
reads digits and number words in English and Lithuanian, in every case form
("trisdešimt dviejų" is 32, "vieną šimtą šešiasdešimt aštuonias" is 168), and
skips article references and dates. Each number in the answer must also be in
an article the answer cites, or in the question. If not, the answer ends with a
warning naming the numbers, and the record has `number_check.ok: false` with
the `unsupported` numbers. The printed result shows `Number check: ok (...)` or
`Number check: NOT IN THE CITED ARTICLES: ...`. A number the answer worked out
itself (for example "14 days" for "dvi savaitės") is also flagged, so the
warning means "check this", not "this is wrong".

**Language of the answer.** We detect the language from function words, not from single letters. An English question that quotes a Lithuanian term (`What is 'išeitinė išmoka'?`) is answered in English. When it is unclear, the answer is in English.

**Quotes as evidence.** The quote is copied exactly from the law file, so it is in Lithuanian. For an English answer, the summary line starting `Meaning (not an official translation):` follows the quote (see Summary above). The printed answer shows `[verified]` or `[NOT VERIFIED]` for each quote.

**Known data problems handled.**

- The approval law has its own articles 1-6, kept apart from the Code's articles 1-6.
- Article `72¹` is not read as 721.
- Articles 85-88 are repealed and have no heading. Each file gives 257 articles.
- Cross-references such as `3 dalis);` in the PDF no longer look like part headings (article 110 was losing points 4-7).
- Section headings at the end of articles in the PDF are removed.
- Decomposed Lithuanian letters in the Word file are normalised to NFC.

A test compares the two versions article by article. Articles not changed by law XV-1058 must be at least 0.98 similar (in practice at least 0.995).

## Project structure

```text
Data_science_LLM_project/
|-- main.py              # entry point: the menu, or a command for command.py
|-- app.py               # Streamlit web chat (streamlit run app.py)
|-- pyproject.toml
|-- docs/                # consolidated Lithuanian Code versions (read)
|   `-- reference/       # amending law and English translation (never read)
|-- examples/questions.json   # 19 development questions
|-- raglib/
|   |-- command.py       # commands, flags and printing
|   |-- pipeline.py      # the numbered steps, in order
|   |-- ingest.py        # read .docx / .pdf
|   |-- articles.py      # clean text, split into articles
|   |-- chunking.py      # articles to passages
|   |-- index.py         # save / load / check the index
|   |-- search.py        # retrieval, word list, bonus
|   |-- answer.py        # prompt and answer model
|   |-- quotes.py        # quote check
|   |-- numbers.py       # number check: numbers in the answer must be in the law
|   |-- summary.py       # the Meaning line and its word count
|   |-- models.py        # installed model lists, menu choice, ":latest"
|   |-- ollama_client.py # Ollama HTTP calls
|   |-- log.py           # logging
|   `-- config.py        # settings
|-- tests/               # 440 tests, no Ollama needed
|-- index/<model>/       # generated, in .gitignore
`-- logs/                # qa_log.jsonl, examples_*.json, retrieval_*.json, summary_comparison_*.json
```

`logs/run_log.txt` is ignored by git. The other logs stay in the project because the course needs saved outputs. `logs/qa_log.jsonl` is the file for the later evaluation.

## Example questions

`examples/questions.json` has 19 development questions: 15 English and 4 Lithuanian. We used them to build the prototype, so the final test set must be new.

| ID | Language | Topic | Expected article |
|---|---|---|---|
| q01 | EN | probation period | 36 |
| q02 | EN | annual leave days | 126 |
| q03 | EN | maximum weekly working time incl. overtime | 114 |
| q04 | EN | maximum duration of a fixed-term contract | 68 |
| q05 | EN | remote work for a parent of a child under 8 | 52 |
| q06 | EN | who sets the minimum wage | 141 |
| q07 | EN | notice when dismissing without the employee's fault | 57 |
| q08 | EN | paternity leave | 133 |
| q09 | EN | maternity leave | 132 |
| q10 | EN | notice when quitting | 55 |
| q11 | EN | extra pay for night work or a public holiday | 144 |
| q12 | EN | when and how often pay is paid | 146 |
| q13 | EN | no work for the employee | 47 |
| q14 | EN | extra hours beyond the schedule | 119 |
| q15 | EN | annual car tax (not in the Code) | none |
| q16 | LT | maximum probation period | 36 |
| q17 | LT | remote work for a parent of a child under 8 | 52 |
| q18 | LT | paternity leave | 133 |
| q19 | LT | who sets the minimum wage | 141 |

## Limitations

- This is not legal advice. Check the official text and the version in force on the date that matters.
- The program is only as current as the files in `docs/`.
- Retrieval is simple cosine similarity. It can miss an article when the question uses very different wording (baseline: 7/14 English, 3/4 Lithuanian on the development questions).
- The model can miscopy a quote. It is then marked NOT VERIFIED. A real example: Gemma wrote "šešimi" where the law says "šešių".
- The model can answer a related but different topic when the right article is not retrieved. We check retrieval and answer quality separately.
- Only hit@5 per language exists. Precision, Recall and MRR (issue #20) are not done yet.
- The 19 questions are development questions. The 30-50 question test set must be new and must not be used for tuning.

