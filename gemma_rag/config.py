"""All main settings for the question-answering prototype.

Change things here rather than in the other files.  The comments explain what
each setting does.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Folders and files
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "documents"      # put law files (.docx / .pdf) here
INDEX_DIR = BASE_DIR / "index"              # search index is saved here
LOGS_DIR = BASE_DIR / "logs"                # every question is saved here
EXAMPLES_FILE = BASE_DIR / "examples" / "questions.json"

# ---------------------------------------------------------------------------
# Ollama and models
# ---------------------------------------------------------------------------

OLLAMA_URL = "http://localhost:11434"

ANSWER_MODEL = "gemma4:12b"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"

# Qwen3-Embedding expects a short task instruction in front of *questions*.
# Documents are embedded without it (see the model card).
EMBEDDING_INSTRUCTION = (
    "Given a legal question, retrieve relevant articles from the "
    "Lithuanian Labour Code that answer the question."
)

# The baseline is plain embedding search with the instruction above.  These
# two optional changes are off by default and are only switched on when we
# want to compare them with the baseline.
#
# 1) Add a few Lithuanian keywords for English legal terms before searching.
USE_WORD_LIST = False

# 2) Add a small bonus for exact word overlap between question and passage.
USE_KEYWORD_BONUS = False

# A small glossary used only when USE_WORD_LIST is on.  It is deliberately
# general; no entry exists for one particular example question.
ENGLISH_TO_LITHUANIAN_TERMS = {
    "annual leave": "kasmetinės atostogos",
    "vacation": "atostogos",
    "leave": "atostogos",
    "employee": "darbuotojas",
    "employees": "darbuotojai",
    "employer": "darbdavys",
    "working time": "darbo laikas",
    "work time": "darbo laikas",
    "working hours": "darbo valandos",
    "overtime": "viršvalandžiai",
    "probation period": "išbandymo terminas",
    "probation": "išbandymo terminas",
    "minimum wage": "minimalusis darbo užmokestis",
    "salary": "darbo užmokestis",
    "wage": "darbo užmokestis",
    "fixed-term": "terminuota darbo sutartis",
    "employment contract": "darbo sutartis",
    "contract": "darbo sutartis",
    "notice period": "įspėjimo terminas",
    "notice": "įspėjimas",
    "termination": "darbo sutarties nutraukimas",
    "dismissal": "atleidimas iš darbo",
    "remote work": "nuotolinis darbas",
    "remote": "nuotolinis",
    "holiday": "šventinė diena",
    "holidays": "atostogos",
    "rest time": "poilsio laikas",
    "maximum": "maksimalus",
    "minimum": "minimalus",
    "weekly": "savaitės",
    "monthly": "mėnesio",
    "annual": "metinis",
    "days": "dienos",
    "hours": "valandos",
    "weeks": "savaitės",
    "months": "mėnesiai",
    "duration": "trukmė",
    "terminate": "nutraukti",
}

# ---------------------------------------------------------------------------
# Which version of the law to answer from
# ---------------------------------------------------------------------------

# None means "use the newest version found in documents/".
# To answer from an older version, put its "valid from" date here, for example:
# LAW_VALID_FROM = "2026-06-07"
LAW_VALID_FROM = None

# ---------------------------------------------------------------------------
# Retrieval and answer settings
# ---------------------------------------------------------------------------

TOP_K = 5                 # how many passages to retrieve
KEYWORD_WEIGHT = 0.25     # bonus size, used only when USE_KEYWORD_BONUS is on
TEMPERATURE = 0.1         # 0 = very deterministic, 1 = creative
TOP_P = 0.9
SEED = 42                 # fixed seed, so a repeated question is reproducible
NUM_CTX = 8192            # Ollama context window, in tokens. Set explicitly!
NUM_PREDICT = 1000        # maximum answer length; enough for answer + evidence
MAX_CONTEXT_CHARS = 12000  # keep the retrieved text below this many characters

# Long articles are split into pieces of at most this many characters.
MAX_CHUNK_CHARS = 1800

# How many passages are sent to the embedding model in one request.
EMBED_BATCH_SIZE = 16

# Timeout for one Ollama request, in seconds.
REQUEST_TIMEOUT = 600

# ---------------------------------------------------------------------------
# The short note printed after every answer
# ---------------------------------------------------------------------------

NOT_LEGAL_ADVICE = {
    "en": "This is general information, not legal advice.",
    "lt": "Tai bendroji informacija, o ne teisinė konsultacija.",
}
