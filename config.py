"""Settings shared by every phase. Edit here rather than in the scripts."""

# --- Phase 1: COVID filter -------------------------------------------------
# Regex fragments, matched case-insensitively. Extend after the hand check (filter_check.csv).
COVID_PATTERNS = [
    r"\bcovid\w*", r"\bcorona(?:virus)?\b", r"\bpandemic\w*", r"\bvaccin\w*", r"\bvax\w*",
    r"\bmasks?\b", r"\bmasking\b", r"\block\s?downs?\b", r"\bquarantin\w*", r"\bsocial(?:ly)? distanc\w*",
    r"\bsix feet\b", r"\b6 feet\b", r"\bstay(?:ing)? at home\b", r"\bshelter in place\b",
    r"\btested (?:positive|negative)\b", r"\bswab\w*",
    r"\bsanitiz\w*", r"\bhand sanitiz\w*", r"\bself[- ]isolat\w*", r"\bisolating\b", r"\bfauci\b",
]
MIN_KEYWORD_HITS = 2        # conversation counts as COVID-related at >= this many hits
SEGMENT_WINDOW = 3          # turns kept either side of a keyword turn
TRIM_EDGE_TURNS = True      # drop first and last turn (may hold audio from before/after the call)
MAX_SEGMENT_TURNS = 12     # longer merged stretches are cut into pieces this size
CHECK_SAMPLE_SIZE = 50      # flagged + unflagged conversations in filter_check.csv

# Column names tried in order when reading CANDOR files (first match wins)
TEXT_COLUMNS = ["utterance", "text", "transcript", "words"]
SPEAKER_COLUMNS = ["speaker", "user_id", "speaker_id"]
START_COLUMNS = ["start", "start_time", "begin"]
DATE_COLUMNS = ["date", "call_date", "created_at", "start_time", "timestamp", "StartDate", "recorded_at"]

# --- Phase 2: topics -------------------------------------------------------
N_TOPICS = 15
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # used only if sentence-transformers is installed

# --- Phase 3 prep: annotation split ---------------------------------------
# Segments drawn across topic x month, then split. Test set is never shown to the LLM.
ANNOTATION_SEGMENTS = 300
SPLIT = {"development": 0.2, "calibration": 0.3, "test": 0.5}

RANDOM_SEED = 42
