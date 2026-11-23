# Lithuanian Labour Code RAG

This is a local question-answering program for the Lithuanian Labour Code (Nr. XII-2603). The law itself is in Lithuanian. We can ask in English or in Lithuanian and the answer comes back in the language of the question. Everything runs on our own computer through [Ollama](https://ollama.com/). This is a university course project, so it is a prototype and not a legal service.

## Architecture

1. **Reading** - we read the consolidated `.docx` and `.pdf` law files in `docs/` and find their version dates, for example `Suvestinė redakcija nuo 2026-11-01 iki 2026-12-31`.
2. **Cleaning and splitting** - we remove amendment notes, page numbers and headings, then split the Code into articles (`36 straipsnis. ...`). Article `72¹` stays `72¹`.
3. **Passages** - a long article is split into passages of at most 1800 characters. Every passage keeps its article number, title and version.
4. **Embeddings** - Ollama embeds the passages (default `qwen3-embedding:0.6b`). We save the vectors with numpy.
5. **Retrieval** - we use cosine similarity over the passages of one law version (the newest by default). Old and new versions are never mixed.
6. **Generation** - an Ollama answer model (default `gemma4:12b`) answers only from the retrieved text and must add a short quote from a cited article.
7. **Quote check** - we compare each quote with the retrieved text and mark it verified or NOT VERIFIED.
8. **Storage** - the index is in `index/<embedding model>/`. Every question is saved to `logs/qa_log.jsonl`.

### Pipeline

`raglib/pipeline.py` runs the steps in order and logs each one as a numbered stage. Every file reads top to bottom in the order things happen.

**Build the index** (`python main.py build-index`)

| Stage | What happens | File |
|---|---|---|
| 1. Read law files | read `.docx` / `.pdf`, clean, split into articles | `ingest.py`, `articles.py` |
| 2. Split into passages | long articles become several passages | `chunking.py` |
| 3. Embed passages | Ollama embeds every passage | `ollama_client.py` |
| 4. Save index | vectors and metadata saved, file fingerprint stored | `index.py` |

**Ask a question** (`python main.py ask ...`)

| Stage | What happens | File |
|---|---|---|
| 1. Search | embed the question, rank passages | `search.py` |
| 2. Ask the answer model | prompt with the excerpts, get the answer | `answer.py` |
| 3. Check quotes | find each quote, check it, add a missing one | `quotes.py` |
| 4. Save record | append the record to `logs/qa_log.jsonl` | `log.py` |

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

When started with `python main.py`, the program also installs the runtime
dependencies from `requirements.txt` before opening the menu or running a
command.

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
python main.py ask "Koks yra maksimalus išbandymo terminas?"
python main.py chat               # several questions in a row
python main.py examples           # run examples/questions.json, save results
python main.py compare-summary    # the same 15 English questions, without then with the summary
python main.py retrieve           # search only, no answer model, hit@5 per language
python main.py keyword-mapping "I was fired without notice" --answer-model gemma4:12b
python main.py keyword-mappings "I was fired" "I quit" "no longer available" --count 3 --answer-model gemma4:12b

python main.py ask --valid-from 2026-06-07 "How long is paternity leave?"
python main.py ask --no-summary "How long is paternity leave for a father?"
python main.py retrieve --word-list --keyword-bonus
python -m pytest -q               # tests, no Ollama needed
```

`python main.py` without a command opens a menu. Option 1 chooses the models.

### Choosing models (issue #19)

| | Answer model | Embedding model |
|---|---|---|
| Default | `gemma4:12b` | `qwen3-embedding:0.6b` |
| Menu | option 1, numbered list of installed models | same |
| Flag | `--answer-model` | `--embedding-model` |
| Env variable | `ANSWER_MODEL` (old `OLLAMA_MODEL` still works) | `EMBEDDING_MODEL` |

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
- CLI: `python main.py keyword-mapping "I was fired without notice" --answer-model gemma4:12b`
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
| Ollama response/read timeout (seconds) | `OLLAMA_READ_TIMEOUT` / legacy `OLLAMA_TIMEOUT` | 600 |
| Interactive menu inactivity timeout (seconds) | `RAG_WAITING_TIME` | 60 |
| Passages returned | `RAG_TOP_K` | 5 |
| Minimum top cosine similarity for relevant retrieval | `RAG_MIN_VECTOR_SIMILARITY` | 0.65 |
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
| Thinking/reasoning mode | `think: false` in Ollama requests | disabled |
| Embedding batch size | `RAG_EMBED_BATCH_SIZE` | 16 |
| Law version (empty = newest) | `RAG_LAW_VALID_FROM` | none |
| Word list | `RAG_USE_WORD_LIST` | false |
| Word-overlap bonus | `RAG_USE_KEYWORD_BONUS` | false |
| Bonus weight | `RAG_KEYWORD_WEIGHT` | 0.25 |
| Plain-English summary for English answers | `RAG_USE_SUMMARY` | true |
| Summary length limits (words) | `RAG_SUMMARY_MIN_WORDS`, `RAG_SUMMARY_MAX_WORDS` | 15, 60 |

Cross-encoder reranking is enabled by default. Disable it for a command with
`--no-cross-encoder`, or set `RAG_USE_CROSS_ENCODER=false` in `.env`.

### Baseline and optional search changes

The baseline is plain embedding search. We can switch on two changes separately, in the settings or per run:

| Change | Flag | What it does |
|---|---|---|
| Word list | `--word-list` | adds Lithuanian keywords for English legal terms and searches with both queries |
| Word-overlap bonus | `--keyword-bonus` | adds `0.25 * word_overlap` to the cosine score |

Both are off by default. Each record stores the settings and the real search queries.

## Data

All raw `.docx` and `.pdf` source files are kept directly in `docs/`.

| File in `docs/` | Version | Source |
|---|---|---|
| `AR_2026-11-01.pdf` | 2026-11-01 to 2026-12-31 (newest, includes amending law XV-1058) | [Seimas legal register](https://e-seimas.lrs.lt/portal/legalAct/lt/TAD/10c6bfd07bd511e6a0f68fd135e6f40c/pKEWaaDDLH) |
| `darbo_kodeksas_etar_2026-06-07_iki_2026-10-31.docx` | 2026-06-07 to 2026-10-31 | [TAR register](https://www.e-tar.lt/portal/lt/legalAct/f6d686707e7011e6b969d7ae07280e89/asr), [Word export](https://www.e-tar.lt/rs/actualedition/f6d686707e7011e6b969d7ae07280e89/jlrUauipfr/format/MSO2010_DOCX/) |
| `Lithuanian_Labour_Code_EN.docx` | English consolidated translation, from 2027-01-01 | Team's unofficial English translation |
| `Lithuanian_Labour_Code_EN.pdf` | English consolidated translation, from 2027-01-01 | Team's unofficial English translation |
| `darbo_kodeksas_261101.docx` | Amending law XV-1058 | Reference only; not used as an indexed Labour Code |

Before the menu or questions, select LT or EN. LT indexing reads the two official
Lithuanian sources. EN indexing uses the English DOCX by preference and falls
back to the English PDF. The amending-law and PDF duplicate sources are excluded
by the language-specific source selector. LT and EN indices are cached separately.

To use a new version, put the `.docx` or `.pdf` in `docs/` and run `build-index`. If `docs/` changes, the program asks for a rebuild.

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
| Quote check | `quotes.py` | Each `[article] "quote"` is checked against the retrieved text, ignoring spaces and line breaks. If no quote is verified, one exact sentence from the cited article is added (marked "added by program"). |
| Log | `log.py` | One JSON line per question: question, version, passages and scores, settings, both models, answer, quote checks, time and token counts. |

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
|   |-- summary.py       # the Meaning line and its word count
|   |-- models.py        # installed model lists, menu choice, ":latest"
|   |-- ollama_client.py # Ollama HTTP calls
|   |-- log.py           # logging
|   `-- config.py        # settings
|-- tests/               # 368 tests, no Ollama needed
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

