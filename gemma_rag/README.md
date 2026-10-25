# Lithuanian Labour Code question answering (local RAG prototype)

A small, local question-answering program for the Lithuanian Labour Code
(Nr. XII-2603). The law itself is in Lithuanian. The main use case is an
**English-speaking user asking in English** and getting an English answer.
Lithuanian questions also work and get a Lithuanian answer, but the project is
not tuned for them.

This is a university course project for the "Knowledge assistants" topic. It is
a first prototype, not a legal service.

## What it does

1. Reads every `.docx` and `.pdf` law file in `documents/`.
2. Reads the version line (for example `Suvestinė redakcija nuo 2026-11-01 iki
   2026-12-31`) and uses the **newest** version by default.
3. Cleans the text: removes amendment-history notes, PDF page numbers, part /
   chapter / section headings and the approval law that comes before the Code.
   All text is normalised to Unicode NFC.
4. Splits the Code into articles (`36 straipsnis. Susitarimas dėl išbandymo`).
   Long articles are split into smaller passages, but every passage keeps its
   article number, title and version.
5. Embeds the passages with `qwen3-embedding:0.6b` and saves the vectors to disk.
6. For a question, retrieves the best passages from **one chosen version only**.
   The default is **plain embedding search** with the Qwen3-Embedding query
   instruction (the baseline). Two optional search changes can be switched on
   separately; both are off by default.
7. Answers with `gemma4:12b`, using only the retrieved text. Every answer that
   relies on the Code must contain a short quote copied from a cited article.
8. Checks each quote against the retrieved text, marks it **verified** or
   **not verified**, and prints the sources, the time and the token counts.
9. Saves every question, retrieval setting, source, score, quote check and
   answer to `logs/qa_log.jsonl`.

## Requirements

- macOS (tested on an Apple M4 MacBook Air, 24 GB RAM, macOS 26).
- Python 3.13.7 at
  `/Library/Frameworks/Python.framework/Versions/3.13/bin/python3`.
- [Ollama](https://ollama.com/) running at `http://localhost:11434`.
- The two models:

```bash
ollama pull gemma4:12b
ollama pull qwen3-embedding:0.6b
```

No Homebrew, `uv`, LangChain or vector database is used.

## Setup

Open a terminal in this folder (`Attempt 1/`):

```bash
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run commands

All commands are run from this folder with the virtual environment active.

```bash
# Build or rebuild the search index after changing anything in documents/
python app.py build-index

# Show the law versions found in the index (newest is marked)
python app.py versions

# Ask one question (newest version is used by default)
python app.py ask "How long is paternity leave for a father?"
python app.py ask "Koks yra maksimalus išbandymo terminas?"

# Ask several questions in a row
python app.py chat

# Run the example questions with the answer model and save the results
python app.py examples

# Retrieval only: no answer model, fast comparison of search settings
python app.py retrieve
python app.py retrieve --word-list --keyword-bonus

# Use an older version of the law (no mixing of versions in one answer)
python app.py ask --valid-from 2026-06-07 "How long is paternity leave?"

# Run the tests (they do not need Ollama)
python -m pytest -q
```

If you run `ask` before building the index, the program tells you to run
`python app.py build-index`. If a law file in `documents/` is added, removed or
changed, the program also asks you to rebuild the index.

## Data

Both files were downloaded on **2026-10-25** and are kept in `documents/`.

| File | Version | Source |
|---|---|---|
| `AR_2026-11-01.pdf` | valid **2026-11-01 to 2026-12-31** (newest; includes amending law Nr. XV-1058) | Seimas legal register: <https://e-seimas.lrs.lt/portal/legalAct/lt/TAD/10c6bfd07bd511e6a0f68fd135e6f40c/pKEWaaDDLH> |
| `darbo_kodeksas_etar_2026-06-07_iki_2026-10-31.docx` | valid **2026-06-07 to 2026-10-31** | Official TAR register: <https://www.e-tar.lt/portal/lt/legalAct/f6d686707e7011e6b969d7ae07280e89/asr> (Word export: <https://www.e-tar.lt/rs/actualedition/f6d686707e7011e6b969d7ae07280e89/jlrUauipfr/format/MSO2010_DOCX/>) |

The program does not rely on these file names. To use a future version, drop
the new `.docx` or `.pdf` into `documents/` and run `python app.py build-index`.
The newest "valid from" date wins.

## Models and settings

Everything important is in **`config.py`**:

- `ANSWER_MODEL = "gemma4:12b"`
- `EMBEDDING_MODEL = "qwen3-embedding:0.6b"`
- `TOP_K = 5` (number of retrieved passages)
- `TEMPERATURE = 0.1`
- `SEED = 42` (fixed seed for the answer model; recorded in the log)
- `NUM_CTX = 8192` (Ollama context window, set explicitly so text is not
  silently cut off)
- `NUM_PREDICT = 1000` (enough room for the answer, the quote and its
  explanation)
- `MAX_CONTEXT_CHARS = 12000` (keeps the retrieved text inside the context)
- `MAX_CHUNK_CHARS = 1800` (long articles are split at paragraph boundaries)
- `LAW_VALID_FROM = None` (set to `"2026-06-07"` to use an older version by
  default)
- `USE_WORD_LIST = False` (optional search change 1)
- `USE_KEYWORD_BONUS = False` (optional search change 2)
- `ENGLISH_TO_LITHUANIAN_TERMS` (small general glossary, used only when
  `USE_WORD_LIST` is on)

### Baseline and the optional search changes

The **baseline** is plain embedding search: the question is embedded with the
Qwen3-Embedding query instruction, passages are compared by cosine similarity,
and the best five are returned. Nothing else is added.

Two changes can be switched on **separately**, either in `config.py` or for one
run with the command-line flags:

| Change | Config setting | CLI flag | What it does |
|---|---|---|---|
| Word list | `USE_WORD_LIST` | `--word-list` | adds Lithuanian keywords for English legal terms and searches with both queries |
| Word-overlap bonus | `USE_KEYWORD_BONUS` | `--keyword-bonus` | adds `KEYWORD_WEIGHT * word_overlap` to the cosine score |

Both are off by default, so the default run is the baseline. Every log record
contains `retrieval_settings`, `settings.use_word_list`,
`settings.use_keyword_bonus` and the actual `retrieval_queries`, so a result can
always be traced back to the search that produced it.

### Measured retrieval results

These are retrieval-only results. The expected article counts as a hit if it is
among the top 5 retrieved articles. The "not in the Code" question is not
counted in the denominator.

Earlier development check on 14 extra questions (7 English, 7 Lithuanian):

| Search | Hits |
|---|---|
| Plain embedding (baseline) | 9/14 |
| Word list + word-overlap bonus | 8/14 |
| Word list alone | 7/14 |
| English questions alone (10), baseline and word list | 6/10 |

On the 19 development questions in `examples/questions.json`:

| Search | English | Lithuanian |
|---|---|---|
| Plain embedding (baseline) | 7/14 | 3/4 |
| Word list + word-overlap bonus | 8/14 | 4/4 |

The optional changes help on this small development set, but the earlier check
did not show an advantage. This is why the baseline stays the default and the
changes stay optional. These questions are for development only; the later
30–50 question test set must be new and must never be used for tuning.

## How it works (for the oral defense)

| Step | File | What happens |
|---|---|---|
| Read | `law.py` | `.docx` is read paragraph by paragraph; `.pdf` is read line by line with PyMuPDF. PDF line wraps are joined, page numbers are dropped, and bold article headings are kept separate from the body. Word superscripts become `¹`, so article **72¹** does not become 721. All text is normalised to Unicode **NFC**, so composed and decomposed Lithuanian letters compare correctly. |
| Clean | `law.py` | The approval law before the Code is skipped by looking for the title `DARBO KODEKSAS`. Amendment notes (`Straipsnio dalies pakeitimai:`, `TAR pastaba:`, act numbers and dates) are removed. Part, chapter and section headings are removed, including PDF headings that share a line with their title. The annex (`priedas`) and the final `Pakeitimai:` list are cut off. |
| Split | `law.py` | Every `N straipsnis. Title` starts a new article. A part/chapter heading starts with a Roman numeral (`I DALIS ...`), so a hard-wrapped cross-reference such as `3 dalis);` stays inside the article instead of ending it. The result is a list of articles with number, title, text, file and version. |
| Chunk | `chunks.py` | Short articles stay whole. Long articles are split at law-paragraph boundaries, then at sentences if one paragraph is still too long. Every piece repeats the article number and title. |
| Index | `indexer.py`, `ollama_client.py` | Each piece is embedded without a task instruction (as the Qwen3-Embedding model card says for documents). Vectors are L2-normalised and saved to `index/embeddings.npy`; metadata goes to `index/index.json`. A SHA-256 fingerprint detects changed files. |
| Search | `search.py` | Baseline: one query, embedded as `Instruct: ...\nQuery: ...`, compared only with passages from the chosen version. The optional word list and word-overlap bonus are two separate settings. |
| Answer | `answer.py`, `ollama_client.py` | The prompt contains only the retrieved excerpts, the article numbers, the version and the question. The model must answer in the question's language, cite article numbers, use no outside knowledge, say when the excerpts do not answer, and add an evidence quote. `num_ctx` is set explicitly, `think=False` keeps separate thinking output out of the answer, and a fixed `seed` makes runs reproducible. |
| Quote check | `answer.py` | The program finds each `[article] "quote"` in the answer, collapses spaces and line breaks, and checks that the quote is really inside the cited article's retrieved text. Each quote is marked verified or not verified. If the model forgot a verified quote but cited an article, the program adds one exact sentence from that article and, for English, asks the model for a one-sentence explanation. |
| Log | `qa.py` | Every question is appended to `logs/qa_log.jsonl` with the question, version, retrieved passages and scores, search settings, answer, quote checks, models, seed, time and token counts. |

### Language of the answer

The language is detected from **function words**, not from single letters. An
English question that quotes a Lithuanian term, for example
`What is 'išeitinė išmoka' and when is it paid?`, is still answered in English.
When the evidence is unclear, the answer is in English. Real Lithuanian
questions (for example `Koks yra maksimalus išbandymo terminas?`) get a
Lithuanian answer.

### Quotes as evidence

Every answer that relies on the Code contains at least one short quote from a
cited article. The quote is copied **exactly as it is in the uploaded law
file**, so it is in Lithuanian. It is never reworded or translated inside the
quotation marks. For an English answer, the quote is followed by an English
translation or plain-English explanation marked
`Meaning (not an official translation):`.

The program checks each quote against the retrieved text, ignoring differences
in spaces and line breaks. The printed answer shows `[verified]` or
`[NOT VERIFIED]` for every quote, and the same checks are saved in the log. A
quote that the model paraphrased is therefore visible, not hidden.

### Known data problems handled

- The approval law at the beginning has its own articles 1–6. These are not
  mixed with the Code's articles 1–6.
- Article **72¹** is kept as `72¹` (not `721`) in both files. The PDF
  superscript and the Word superscript run are converted to `¹`; there is no
  hard-coded "72" rule.
- Articles **85–88** are repealed as a whole section and have no `straipsnis`
  heading, so they are simply absent. Each file yields **257 article headings**:
  articles 1–260 plus 72¹, minus 85–88.
- The PDF used to lose points 4)–7) of **article 110** because hard-wrapped
  cross-references such as `3 dalis);` looked like part headings. Part headings
  now require a Roman numeral, and article 110 matches the Word text exactly.
- The PDF used to keep the next section's heading at the end of 17 articles
  (for example `ANTRASIS SKIRSNIS PAPILDOMOS DARBO SUTARTIES SĄLYGOS`). Section
  headings with their title on the same line are now removed.
- The Word file stored some letters in decomposed form. Everything is
  normalised to NFC, so identical-looking words match.
- Amendment notes and the list of amending laws are removed from the passages.
- PDF hard wraps, page numbers and headings split over several lines are
  handled.

A test compares the two versions article by article. Articles not changed by
the amending law Nr. XV-1058 must have a word-level similarity of at least
0.98; in practice all 219 unchanged articles are at least 0.995.

## Files created at runtime

```
index/index.json          information about every passage and law version
index/embeddings.npy      one vector per passage
logs/qa_log.jsonl         one JSON line per question (for later evaluation)
logs/examples_*.json      the full result of one `python app.py examples` run
logs/retrieval_*.json     one retrieval-only comparison run
```

The `index/` folder is in `.gitignore` because it can be rebuilt. The `logs/`
folder is **not** ignored: the course requires saved outputs, so the results
stay in the project.

The JSONL log is the file to use for the later 30–50 question evaluation. It
contains the retrieved article numbers, scores, passage text and quote checks,
so retrieval quality and answer quality can be checked separately.

## Example questions

`examples/questions.json` contains **19 development questions**: 15 English and
4 Lithuanian. Every one has `"split": "development"`. They were used to build
and check the prototype, so the later test set must contain new questions.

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

`python app.py retrieve` prints the expected article, the retrieved articles and
the top-5 hit for every question, with separate totals for English and
Lithuanian. It does not call the answer model. `python app.py examples` runs the
same questions through the full pipeline and saves the answers.

## Limitations

- **Not legal advice.** The answer is general information from the law text.
- The answer is only as current as the law file in `documents/`. If the Code is
  amended, download a new version and rebuild the index.
- Retrieval is simple in-memory cosine similarity, not a production search
  engine. It can miss an article, especially if the question uses very different
  wording. On the 19 development questions the baseline finds the expected
  article in the top 5 for 7 of 14 answerable English questions and 3 of 4
  Lithuanian questions.
- The earlier development check did **not** show that the word list or the
  word-overlap bonus helps. Plain embedding search is therefore the default.
  Treat the optional changes as something to evaluate, not as an improvement
  that is already proven.
- The answer model can paraphrase a detail incorrectly even when the article is
  correct. The cited article, the quote check and the saved excerpt let the user
  check it. Quotes that the model paraphrased are marked `[NOT VERIFIED]`.
- The model does not always follow the "related but different topic" rule. In
  the 19-question development run it answered about overtime limits and pay
  when the specific article about being required to work extra hours was not
  retrieved. Retrieval quality and answer quality therefore have to be checked
  separately.
- Only one version is used per answer, by design. Old and new rules are never
  mixed.
- No final 30–50 question test set is built yet. The current questions are
  development questions only.

## Project structure

```
Attempt 1/
├── app.py                 command-line interface
├── config.py              all main settings
├── law.py                 reading, cleaning and splitting the law
├── chunks.py              splitting articles into searchable passages
├── indexer.py             building/loading/checking the index
├── search.py              embedding search + optional word list / bonus
├── answer.py              prompt, language detection, quotes, answer model
├── qa.py                  orchestration + JSONL logging
├── ollama_client.py       small Ollama HTTP helpers
├── requirements.txt       pinned dependencies
├── documents/             the law files (input)
├── examples/questions.json
├── tests/                 tests that do not need Ollama
├── index/                 generated index (ignored by git)
└── logs/                  saved question and retrieval results (kept)
```
