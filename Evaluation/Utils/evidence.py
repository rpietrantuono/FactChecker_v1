"""Evidence pools: the evidence every controlled system receives.

Design
------
For each claim and condition, ONE list of sentences (the "pool") is built once
by `Evaluation.Setup.build_evidence_pools` and stored on disk. Every controlled
runner reads the same pool, so systems differ only in what they do with it:

  PromptStuffing  puts the whole pool in the prompt
  SparseRAG       keeps the BM25 top-N sentences of the pool
  HybridRAG       BM25 first stage, then embedding re-ranking, top-N
  FoxAI           runs its preprocessing + GraphRAG pipeline on the pool

A claim's "store" is the text it may be checked against:
  AVeriTeC  the claim's knowledge-store file
  FEVER     the sentences of its gold Wikipedia pages (for NEI claims, which
            have no gold page, the pages returned by a full-text search)

The robustness datasets steer the pool through optional fields of a row:
  evidence_ids  stores that REPLACE the claim's own one ([] = no evidence)
  noisy_ids     stores of unrelated claims, added on top
  conflict_ids  store of a claim with the opposite label, added on top
"""

import json
import os
import re
import sqlite3

from rank_bm25 import BM25Plus

DEFAULT_TOP_K = 30  # sentences taken from the claim's own store
DEFAULT_EXTRA_TOP_K = 10  # sentences taken from each added store
DEFAULT_MAX_SENTENCE_CHARS = 1000

_STOPWORDS = frozenset(
    "a an and are as at be been by for from had has have he her his in is it its "
    "of on or she that the their there they this to was were which who will with "
    "not no did does do than then into about after before over under also".split()
)


# --------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------
def tokenize(text):
    return re.findall(r"\w+", str(text).lower())


def clean_sentences(sentences, max_chars=DEFAULT_MAX_SENTENCE_CHARS):
    """Strips, drops empties and duplicates (order kept), caps very long items."""
    seen, out = set(), []
    for s in sentences or []:
        s = " ".join(str(s).split())
        if not s:
            continue
        if max_chars and len(s) > max_chars:
            s = s[:max_chars].rstrip() + " ..."
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def bm25_rank(query, sentences):
    """All sentences, most relevant first. Ties keep the input order."""
    if not sentences:
        return []
    corpus = [tokenize(s) or ["_"] for s in sentences]
    # BM25+ keeps every matching term's weight positive. Plain Okapi BM25 gives
    # zero or negative weight to terms found in half of the sentences or more,
    # which happens all the time in a pool of a few dozen sentences.
    scores = BM25Plus(corpus).get_scores(tokenize(query))
    order = sorted(range(len(sentences)), key=lambda i: (-float(scores[i]), i))
    return [sentences[i] for i in order]


def bm25_top(query, sentences, n):
    return bm25_rank(query, sentences)[: max(int(n), 0)]


# --------------------------------------------------------------------------
# Pool construction (pure functions, used by the pool builder)
# --------------------------------------------------------------------------
def build_pool(
    query,
    own,
    gold=(),
    extras=(),
    top_k=DEFAULT_TOP_K,
    extra_top_k=DEFAULT_EXTRA_TOP_K,
    max_chars=DEFAULT_MAX_SENTENCE_CHARS,
):
    """Builds the pool for one claim.

    own     sentences of the claim's own store(s)
    gold    sentences annotated as evidence (always kept; FEVER only)
    extras  list of (kind, sentences) for each added store

    Returns a list of {"text", "kind"}; kind is one of gold / own / the extra
    kinds. `kind` is for analysis only and is never shown to a system.
    The final order is by BM25 relevance to the query over the whole pool, so
    the position of a sentence does not reveal where it came from.
    """
    gold = clean_sentences(gold, max_chars)
    taken = set(gold)
    kinds = {g: "gold" for g in gold}

    own = [s for s in clean_sentences(own, max_chars) if s not in taken]
    for s in bm25_top(query, own, max(top_k - len(gold), 0)):
        kinds[s] = "own"
        taken.add(s)

    for kind, sentences in extras:
        candidates = [s for s in clean_sentences(sentences, max_chars) if s not in taken]
        for s in bm25_top(query, candidates, extra_top_k):
            kinds[s] = kind
            taken.add(s)

    return [{"text": s, "kind": kinds[s]} for s in bm25_rank(query, list(kinds))]


def averitec_store_ids(data):
    """Ordered ids of the knowledge stores to load for one dataset row."""
    if "evidence_ids" in data:
        ids = list(data.get("evidence_ids") or [])
    else:
        ids = [data.get("internal_id")]
    ids += list(data.get("noisy_ids") or [])
    ids += list(data.get("conflict_ids") or [])
    return [i for i in ids if i is not None]


def collect_averitec_sentences(retriever, data):
    """All sentences of every store named by a row (no ranking, no limit)."""
    sentences = []
    for store_id in averitec_store_ids(data):
        found = retriever.get_evidence_for_claim(store_id)
        if found:
            sentences.extend(found)
    return sentences


# --------------------------------------------------------------------------
# FEVER: Wikipedia lookups
# --------------------------------------------------------------------------
def _detok(text):
    for src, dst in (
        ("-LRB-", "("),
        ("-RRB-", ")"),
        ("-LSB-", "["),
        ("-RSB-", "]"),
        ("-COLON-", ":"),
    ):
        text = text.replace(src, dst)
    return text


def fever_page_title(page_id):
    return _detok(str(page_id).replace("_", " ")).strip()


def fever_page_sentences(cursor, page_id):
    """[(sentence_number, "Title: sentence"), ...] for one Wikipedia page.

    The title is prepended because FEVER sentences often refer to the page
    subject only by pronoun.
    """
    cursor.execute("SELECT lines FROM wiki_articles WHERE page_id = ?", (page_id,))
    row = cursor.fetchone()
    if not row or not row[0]:
        return []
    title = fever_page_title(page_id)
    out = []
    for line in row[0].split("\n"):
        parts = line.split("\t")
        if len(parts) > 1 and parts[0].isdigit() and parts[1].strip():
            out.append((int(parts[0]), f"{title}: {_detok(parts[1]).strip()}"))
    return out


def fever_evidence_keys(evidence):
    """Ordered, unique (page_id, sentence_number) pairs of a FEVER row."""
    keys = []
    for evidence_set in evidence or []:
        for ev in evidence_set:
            if len(ev) > 3 and ev[2] is not None and ev[3] is not None:
                key = (ev[2], int(ev[3]))
                if key not in keys:
                    keys.append(key)
    return keys


def fever_store(cursor, evidence):
    """(gold sentences, other sentences of the same pages) for a FEVER row."""
    keys = fever_evidence_keys(evidence)
    gold_keys = set(keys)
    gold, others = [], []
    for page_id in dict.fromkeys(page for page, _ in keys):
        for number, text in fever_page_sentences(cursor, page_id):
            (gold if (page_id, number) in gold_keys else others).append(text)
    return gold, others


def fever_search_pages(cursor, claim, limit=2):
    """Page ids from the full-text index for a claim with no gold page.

    Tries all content words first (precise), then any of them (broad).
    Returns [] if the index is missing or the query fails.
    """
    words = [w for w in dict.fromkeys(tokenize(claim)) if len(w) > 2 and w not in _STOPWORDS]
    words = words[:12]
    if not words or limit <= 0:
        return []
    for joiner in (" ", " OR "):
        match = joiner.join(f'"{w}"' for w in words)
        try:
            cursor.execute(
                "SELECT page_id FROM wiki_fts WHERE wiki_fts MATCH ? ORDER BY rank LIMIT ?",
                (match, limit),
            )
            pages = [r[0] for r in cursor.fetchall()]
        except sqlite3.Error:
            return []
        if pages:
            return pages
    return []


# --------------------------------------------------------------------------
# Pool files
# --------------------------------------------------------------------------
def pools_dir(dataset):
    dataset = str(dataset).upper()
    return os.getenv(f"{dataset}_POOLS_DIR", os.path.join("Datasets", dataset, "Pools"))


def pool_path(dataset, experiment_type, use_metadata=False):
    suffix = "_meta" if (use_metadata and str(dataset).upper() == "AVERITEC") else ""
    return os.path.join(pools_dir(dataset), f"{experiment_type}{suffix}.jsonl")


class EvidencePools:
    """Read-only access to the pool file of one (dataset, condition, metadata)."""

    def __init__(self, dataset, experiment_type, use_metadata=False):
        self.path = pool_path(dataset, experiment_type, use_metadata)
        if not os.path.exists(self.path):
            raise FileNotFoundError(
                f"Evidence pool file not found: {self.path}. Build it first with "
                "`python -m Evaluation.Setup.build_evidence_pools`."
            )
        self._pools = {}
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    self._pools[str(row["internal_id"])] = row["sentences"]

    def __len__(self):
        return len(self._pools)

    def items(self, internal_id):
        """[{"text", "kind"}] for a claim. Raises KeyError for an unknown claim."""
        key = str(internal_id)
        if key not in self._pools:
            raise KeyError(f"Claim {key} has no entry in {self.path}")
        return self._pools[key]

    def sentences(self, internal_id):
        return [item["text"] for item in self.items(internal_id)]
