"""
Selection filters for the standard data pipeline (CS-433 Project 2, Option A -- focus: data sources & quality).

A filter SELECTS documents, it can never change them (stage 3 of nanochat/datapipe.py). Declare one per source in
the data config; nanochat/datapipe.py:load_filter resolves "my_filters:<fn>" with importlib, so this file must stay
in the repository ROOT:

    "web_edu": {"registry": "fineweb", "num_shards": 6, "filter": "my_filters:edu_keep", "data_flops": 5.1e17}

Contract (nanochat/datapipe.py:320):   keep = fn(document, record)   -> True keeps the document.

  * Pretraining sources: `document` is the formatted text (str), `record` is the raw dataset row, holding ONLY the
    fields declared in scripts/prepare_data.py SOURCES[...]["columns"]:
        fineweb -> text, url, language_score, token_count   |   finemath -> text   |   codeparrot -> content
    So never index `record` directly: always .get() with a default, so one filter works across sources.
  * Filters run in order in a single process and may keep state (near_dedup does).
  * A filter that raises aborts the whole build, so each is wrapped in @_safe: it defaults to KEEP and reports the
    first few failures rather than dying halfway through a multi-hour build.
  * REPRODUCIBILITY: the graders rebuild these sources and compare fingerprints, so a filter must be deterministic
    ACROSS PROCESSES. Never use the built-in hash() on str/bytes -- it is salted per process (PYTHONHASHSEED).
  * COST: rule-based filtering and hashing are free (data_flops 0). Model-based selection is declared, not charged
    against B (README section 8, rule 5) -- see scripts/score_data.py.
"""

import os
import re
import zlib
import functools

import numpy as np

from nanochat.common import get_base_dir
from nanochat.datapipe import doc_text, doc_key

MAX_SCAN_CHARS = 20000          # only scan the head of a document: this runs over millions of documents
_MAX_FAILURES_REPORTED = 5
_failures = {}


def _safe(fn):
    """A filter must never raise: an exception aborts the whole build. On failure, keep the document."""
    @functools.wraps(fn)
    def wrapper(document, record):
        try:
            return bool(fn(document, record))
        except Exception as e:  # deliberately broad: see the module docstring
            n = _failures.get(fn.__name__, 0) + 1
            _failures[fn.__name__] = n
            if n <= _MAX_FAILURES_REPORTED:
                print(f"[my_filters] {fn.__name__} failed ({type(e).__name__}: {e}); keeping the document")
            return True
    return wrapper


def _text(document):
    """The text of a pretraining document, or all message contents of an SFT conversation."""
    return doc_text(document)


# -----------------------------------------------------------------------------
# 1) MODEL-BASED SELECTION (the project's main data lever)
#
# An open-weight quality classifier scores FineWeb documents in a batched GPU pre-pass
# (scripts/score_data.py), which also turns a chosen threshold into a sorted list of document keys. This filter
# is only the membership test.
#
# Why two passes instead of calling the model here: filters run per document in a single CPU process inside
# build_source's loop (nanochat/datapipe.py:313), so a GPU forward per document would be millions of unbatched
# calls dominated by Python overhead. Batching requires knowing the documents up front, hence the pre-pass.
#
# The key is nanochat/datapipe.py:doc_key -- the pipeline's OWN document identity (SHA-1 of the whitespace-
# normalized text, as used by dedup and exclusion lists), truncated to its first 8 bytes. Using the pipeline's
# function means the keys cannot drift from the ones dedup sees. At ~5M documents a 64-bit key collides with
# probability ~1e-6, which is far below the noise of everything else here.
#
# The keep-list is held as a sorted uint64 array and probed with np.searchsorted: ~36 MB and ~2 us per lookup,
# where a Python set of the same keys would cost ~250 MB. Decontamination dominates the build either way.

_keeplists = {}


def keeplist_path(name):
    return os.path.join(get_base_dir(), "keeplists", f"{name}.npy")


def load_keeplist(name):
    """Load (once, cached) the sorted uint64 keep-list written by scripts/score_data.py."""
    if name not in _keeplists:
        path = keeplist_path(name)
        assert os.path.exists(path), (
            f"No keep-list at {path}. Build it first:\n"
            f"  python -m scripts.score_data --source web_edu\n"
            f"  python -m scripts.score_data --source web_edu --from-scores --out-name {name} "
            f"--target-tokens 1.9e9 --write")
        keys = np.load(path)
        assert keys.dtype == np.uint64 and keys.ndim == 1, f"{path}: expected a 1-D uint64 array, got {keys.dtype}"
        assert np.all(keys[:-1] <= keys[1:]), f"{path}: keep-list must be sorted for searchsorted lookups"
        _keeplists[name] = keys
        print(f"[my_filters] loaded keep-list {path}: {len(keys):,} documents")
    return _keeplists[name]


def key_u64(document):
    """The first 8 bytes of the pipeline's own document key, as a uint64."""
    return np.uint64(int(doc_key(document)[:16], 16))


def _keeplist_filter(name):
    """Build a filter bound to one keep-list. Two thresholds = two keep-lists = two filters, one scoring pass.

    A filter receives only (document, record), never the name of the source being built, so the keep-list cannot be
    chosen at call time: it is bound here instead. nanochat/datapipe.py:load_filter resolves "my_filters:<name>"
    with getattr, so these module-level names are usable in a data config exactly like a def.
    """
    def keep(document, record):
        keys = load_keeplist(name)
        k = key_u64(document)
        i = np.searchsorted(keys, k)
        if i >= len(keys) or keys[i] != k:
            return False
        return near_dedup(document, record)
    keep.__name__ = f"keeplist[{name}]"
    keep.__doc__ = f"Keep documents selected by the quality classifier into keep-list {name!r}, minus near-duplicates."
    return _safe(keep)


edu_keep = _keeplist_filter("web_edu")                 # the chosen operating point (exp3)
edu_keep_strict = _keeplist_filter("web_edu_strict")   # a stricter threshold, same scoring pass (exp5)


# -----------------------------------------------------------------------------
# 2) Near-duplicate removal. The FineWeb 10BT sample is NOT deduplicated across crawls, and the pipeline removes
# only EXACT duplicates within a source (datapipe.py stage 4) -- so a recrawl with a changed header or date
# survives. Bottom-k MinHash sketch with LSH banding:
#   shingles: word 5-grams of the first SKETCH_WORDS words, hashed with zlib.crc32 (stable across processes)
#   sketch:   the SKETCH_SIZE smallest shingle hashes (a bottom-k sketch; overlap estimates Jaccard similarity)
#   key:      BANDS disjoint pairs of sketch values, each packed into one int for cheap set membership
# A document is dropped when any band key was seen before, i.e. it shares a chunk of its head with an earlier doc.
# Cost: ~SKETCH_WORDS crc32 calls per document (minutes of CPU over millions of docs, and CPU is free) plus one int
# per band in a set (~100-200 MB for a few million documents).

SHINGLE = 5
SKETCH_WORDS = 400
SKETCH_SIZE = 8
BANDS = 4
_WORD_RE = re.compile(r"[a-z0-9]+")
_seen_bands = set()


def _sketch(text):
    words = _WORD_RE.findall(text.lower())[:SKETCH_WORDS]
    if len(words) < SHINGLE:
        return None
    hashes = {zlib.crc32(" ".join(words[i:i + SHINGLE]).encode("utf-8")) for i in range(len(words) - SHINGLE + 1)}
    if len(hashes) < 2 * BANDS:
        return None
    return sorted(hashes)[:SKETCH_SIZE]


@_safe
def near_dedup(document, record):
    """Drop documents that share a 5-gram sketch band with an earlier document of the same source."""
    sketch = _sketch(_text(document)[:MAX_SCAN_CHARS])
    if sketch is None:
        return True  # too short to fingerprint: leave it to the pipeline's exact dedup
    keys = [(sketch[2 * b] << 32) | sketch[2 * b + 1] for b in range(min(BANDS, len(sketch) // 2))]
    if any(k in _seen_bands for k in keys):
        return False
    _seen_bands.update(keys)
    return True


# -----------------------------------------------------------------------------
# 3) Rule-based web quality -- the CONTROL for model-based selection. Without this, the report can only claim
# "classifier-filtered web beats raw web", not "the classifier beat a 20-line heuristic". `language_score` and
# `token_count` ride along with FineWeb's rows for free (prepare_data declares them in `columns`), so this costs
# nothing and needs no model: data_flops 0.

MIN_LANGUAGE_SCORE = 0.9
MIN_TOKENS, MAX_TOKENS = 64, 8192
MIN_CHARS, MAX_CHARS = 256, 60000


@_safe
def confident_english(document, record):
    """Confidently-English documents of a reasonable length. Falls back to a character window off FineWeb."""
    score = record.get("language_score")
    if score is not None and float(score) < MIN_LANGUAGE_SCORE:
        return False
    tokens = record.get("token_count")
    if tokens is not None:
        return MIN_TOKENS <= int(tokens) <= MAX_TOKENS
    return MIN_CHARS <= len(_text(document)) <= MAX_CHARS


@_safe
def quality_web(document, record):
    """confident_english AND near_dedup -- the rule-based counterpart of edu_keep (a source takes one filter)."""
    return confident_english(document, record) and near_dedup(document, record)


# -----------------------------------------------------------------------------
# 4) Arithmetic-dense selection -- targets the `arithmetic` subset ("What is 90 times 37?"), which no catalog
# dataset contains and which the baseline scores 2% on. Both surface forms matter: the eval prompt is in WORDS,
# while the calculator tool the model may call (nanochat/engine.py:48) only accepts SYMBOLS, so a document showing
# both teaches the translation. Rule-based => data_flops 0.

_ARITH_WORDS = r"(?:times|plus|minus|multiplied\s+by|divided\s+by|added\s+to|subtracted\s+from)"
_ARITH_CORE = [
    re.compile(rf"\d+\s*{_ARITH_WORDS}\s*\d+", re.IGNORECASE),        # "90 times 37"
    re.compile(r"\d+\s*[-+*/x\u00d7\u00b7\u00f7]\s*\d+\s*=\s*-?\d"),  # "90 * 37 = 3330"
]
_QUESTION_FORM = re.compile(r"what\s+is\s+\d+", re.IGNORECASE)
MIN_ARITH_HITS = 2


@_safe
def arithmetic_qa(document, record):
    """Keep documents doing arithmetic on explicit numbers more than once (or once, if phrased as a question)."""
    text = _text(document)[:MAX_SCAN_CHARS]
    hits = sum(len(p.findall(text)) for p in _ARITH_CORE)
    if hits >= MIN_ARITH_HITS:
        return True
    return hits >= 1 and _QUESTION_FORM.search(text) is not None


# -----------------------------------------------------------------------------
# 5) Leo's first filters (configs/data/mathcode_v1/v2/v3.json and the ablations): web_hq, codeparrot, finemath_big,
# codeparrot_big. Kept verbatim (NOT wrapped in @_safe) so those sources rebuild to the same fingerprints.
# Not used by our final model (configs/data/final.json). Careful: web_quality (here) != quality_web (section 3).

def web_quality(document, record):
    # FineWeb : garder les pages clairement en anglais et assez longues
    return record["language_score"] >= 0.9 and record["token_count"] >= 200

def clean_code(document, record):
    # CodeParrot : garder les fichiers de taille raisonnable, sans lignes géantes
    # (souvent des données ou du code généré), et qui définissent des fonctions
    lines = document.splitlines()
    if not (20 <= len(lines) <= 1000):
        return False
    return max(len(l) for l in lines) <= 200 and "def " in document


# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # Self-test of the regexes, the sketch and the key, so a typo cannot silently empty a source:
    #   python my_filters.py
    for t in ["Q: What is 90 times 37? A: 3330. And what is 12 plus 5? That is 17.",
              "We compute 48 * 12 = 576 and then 576 - 76 = 500 to finish."]:
        assert arithmetic_qa(t, {}), f"should keep: {t!r}"
    for t in ["The history of the Roman empire spans many centuries of conflict and trade.",
              "Chapter 3 introduces the notion of a topological space without any computation."]:
        assert not arithmetic_qa(t, {}), f"should drop: {t!r}"

    doc = " ".join(f"word{i}" for i in range(200))
    assert near_dedup(doc, {}), "first sighting is kept"
    assert not near_dedup(doc, {}), "a repeat must be dropped"
    assert not near_dedup(doc + " and a different tail", {}), "near-duplicate head must be dropped"
    assert near_dedup(" ".join(f"other{i}" for i in range(200)), {}), "an unrelated document is kept"

    assert confident_english("x" * 1000, {"language_score": 0.95, "token_count": 300})
    assert not confident_english("x" * 1000, {"language_score": 0.5, "token_count": 300})
    assert not confident_english("x" * 1000, {"language_score": 0.95, "token_count": 3})
    assert confident_english("y" * 1000, {}), "no metadata -> character window"

    # the keep-list key must be derived from the pipeline's own doc_key, and be stable
    text = "a stable document"
    assert key_u64(text) == np.uint64(int(doc_key(text)[:16], 16))
    assert key_u64(text) == key_u64("a  stable\ndocument"), "doc_key normalizes whitespace, so these are one doc"
    assert callable(edu_keep) and callable(edu_keep_strict)
    assert edu_keep is not edu_keep_strict, "the two thresholds must be separate filters"
    # the data config must be able to resolve these names. (Identity would fail here: running this file as
    # __main__ means importlib imports a SECOND copy of the module, so compare by name, not by object.)
    import nanochat.datapipe as _dp
    assert _dp.load_filter("my_filters:edu_keep").__name__ == "keeplist[web_edu]"
    assert _dp.load_filter("my_filters:edu_keep_strict").__name__ == "keeplist[web_edu_strict]"
    assert callable(_dp.load_filter("my_filters:quality_web"))
    assert callable(_dp.load_filter("my_filters:arithmetic_qa"))
    assert callable(_dp.load_filter("my_filters:web_quality"))
    assert callable(_dp.load_filter("my_filters:clean_code"))
    assert _failures == {}, f"a filter raised during the self-test: {_failures}"
    print("my_filters self-test: all checks passed")
