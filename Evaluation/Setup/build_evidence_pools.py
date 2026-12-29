"""Builds the evidence pools: the sentences every controlled system receives.

Run once, after generating the robustness datasets and before any controlled
runner. The pools are plain JSONL files, one per dataset / condition (and, for
AVeriTeC, per metadata mode), so they can be inspected and archived:

    Datasets/FEVER/Pools/standard.jsonl
    Datasets/AVERITEC/Pools/noisy.jsonl
    Datasets/AVERITEC/Pools/noisy_meta.jsonl      (query enriched with metadata)

Each line: {"internal_id", "query", "sentences": [{"text", "kind"}, ...]}
`kind` (gold / own / noise / conflict) is for analysis only; systems never see it.

Usage:
    python -m Evaluation.Setup.build_evidence_pools
    python -m Evaluation.Setup.build_evidence_pools --datasets FEVER --conditions standard noisy

Settings (environment): EVIDENCE_TOP_K (30), EVIDENCE_EXTRA_TOP_K (10),
EVIDENCE_MAX_SENTENCE_CHARS (1000), FEVER_NEI_PAGES (2).

Next to each pool file, <pool>.info.json records the settings and the checksum
of the dataset file it was built from; `--check` compares them with the current
ones, so results are never produced from pools that no longer match.
"""

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from collections import Counter

import dotenv

from Evaluation.Setup.generate_robustness_datasets import robustness_path
from Evaluation.Utils.averitec_retriever import AVeriTeCKnowledgeRetriever
from Evaluation.Utils.dataset_manager import DatasetManager
from Evaluation.Utils.evidence import (
    DEFAULT_EXTRA_TOP_K,
    DEFAULT_MAX_SENTENCE_CHARS,
    DEFAULT_TOP_K,
    build_pool,
    fever_page_sentences,
    fever_search_pages,
    fever_store,
    pool_path,
)
from log import Logger

dotenv.load_dotenv("key.env", override=False)
logger = Logger("build_evidence_pools").get_logger()

ALL_CONDITIONS = ("standard", "noisy", "irrelevant", "missing", "conflicting")


def pool_settings():
    """The settings a pool depends on. Stored next to each pool file."""
    return {
        "EVIDENCE_TOP_K": int(os.getenv("EVIDENCE_TOP_K", DEFAULT_TOP_K)),
        "EVIDENCE_EXTRA_TOP_K": int(os.getenv("EVIDENCE_EXTRA_TOP_K", DEFAULT_EXTRA_TOP_K)),
        "EVIDENCE_MAX_SENTENCE_CHARS": int(
            os.getenv("EVIDENCE_MAX_SENTENCE_CHARS", DEFAULT_MAX_SENTENCE_CHARS)
        ),
        "FEVER_NEI_PAGES": int(os.getenv("FEVER_NEI_PAGES", "2")),
    }


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stamp_path(pool_file):
    return pool_file + ".info.json"


def pool_stamp(dataset_file):
    return {"settings": pool_settings(), "dataset_sha256": file_sha256(dataset_file)}


def standard_dataset_path(dataset):
    if dataset == "FEVER":
        return os.getenv("FEVER_DATASET_PATH", "Datasets/FEVER/fever_dev_dataset.jsonl")
    return os.getenv("AVERITEC_DATASET_PATH", "Datasets/AVERITEC/averitec_dev_dataset.json")


def check_pools(datasets, conditions, metadata_modes):
    """Returns (missing, stale): pool files to build, and pool files built with
    other settings or from another version of the dataset file."""
    missing, stale = [], []
    for dataset in datasets:
        standard_path = standard_dataset_path(dataset)
        for condition in conditions:
            source = standard_path if condition == "standard" else robustness_path(dataset, condition)
            for use_meta in ([False] if dataset == "FEVER" else metadata_modes):
                pool_file = pool_path(dataset, condition, use_meta)
                if not os.path.exists(pool_file) or not os.path.exists(source):
                    missing.append(pool_file)
                    continue
                try:
                    with open(stamp_path(pool_file), encoding="utf-8") as f:
                        stamp = json.load(f)
                except (OSError, ValueError):
                    stamp = None
                if stamp is None or any(stamp.get(k) != v for k, v in pool_stamp(source).items()):
                    stale.append(pool_file)
    return missing, stale


def _load_rows(dataset, condition, standard_path):
    """Rows of one condition, each with its `internal_id`."""
    path = standard_path if condition == "standard" else robustness_path(dataset, condition)
    if not os.path.exists(path):
        return None, path
    with open(path, "r", encoding="utf-8") as f:
        if dataset == "FEVER":
            rows = [json.loads(line) for line in f if line.strip()]
        else:
            rows = json.load(f)
    for i, row in enumerate(rows):
        if not row.get("internal_id"):
            row["internal_id"] = str(i)
    return rows, path


class FeverStores:
    """Store of a FEVER claim: (gold sentences, other sentences of its pages)."""

    def __init__(self, base_rows):
        db_path = os.getenv("FEVER_WIKIPEDIA_DB_PATH", "Datasets/FEVER/fever_wiki.db")
        if not os.path.exists(db_path):
            raise FileNotFoundError(f"FEVER Wikipedia database not found: {db_path}")
        self.conn = sqlite3.connect(f"file:{os.path.abspath(db_path)}?mode=ro", uri=True)
        self.cursor = self.conn.cursor()
        self.base = {str(r["internal_id"]): r for r in base_rows}
        self.nei_pages = int(os.getenv("FEVER_NEI_PAGES", "2"))
        self._cache = {}

    def get(self, claim_id):
        claim_id = str(claim_id)
        if claim_id not in self._cache:
            row = self.base[claim_id]
            gold, others = fever_store(self.cursor, row.get("evidence"))
            if not gold and not others and self.nei_pages > 0:
                # No gold page (NEI claims): use the pages a search returns.
                for page in fever_search_pages(self.cursor, row.get("claim", ""), self.nei_pages):
                    others += [text for _, text in fever_page_sentences(self.cursor, page)]
            self._cache[claim_id] = (gold, others)
        return self._cache[claim_id]

    def close(self):
        self.conn.close()


class AveritecStores:
    """Store of an AVeriTeC claim: ([], sentences of its knowledge-store file)."""

    def __init__(self, base_rows):
        self.retriever = AVeriTeCKnowledgeRetriever()

    def get(self, claim_id):
        return [], list(self.retriever.get_evidence_for_claim(claim_id) or [])

    def close(self):
        pass


def pool_for_row(row, stores, query, top_k, extra_top_k, max_chars):
    own_id = str(row["internal_id"])
    replaced = "evidence_ids" in row
    own_ids = [str(i) for i in (row.get("evidence_ids") or [])] if replaced else [own_id]

    gold, own = [], []
    for store_id in own_ids:
        store_gold, store_other = stores.get(store_id)
        if store_id == own_id and not replaced:
            gold += store_gold
            own += store_other
        else:  # someone else's evidence is never "gold" for this claim
            own += store_gold + store_other

    extras = []
    for kind, field in (("noise", "noisy_ids"), ("conflict", "conflict_ids")):
        for store_id in row.get(field) or []:
            store_gold, store_other = stores.get(str(store_id))
            extras.append((kind, store_gold + store_other))

    return build_pool(query, own, gold, extras, top_k, extra_top_k, max_chars)


def build_for_dataset(dataset, conditions, metadata_modes):
    os.environ["EXPERIMENT_ACTIVE_DATASET"] = dataset
    manager = DatasetManager()
    standard_path = manager.fever_path if dataset == "FEVER" else manager.averitec_path

    base_rows, _ = _load_rows(dataset, "standard", standard_path)
    if base_rows is None:
        raise FileNotFoundError(f"Standard dataset not found: {standard_path}")

    top_k = int(os.getenv("EVIDENCE_TOP_K", DEFAULT_TOP_K))
    extra_top_k = int(os.getenv("EVIDENCE_EXTRA_TOP_K", DEFAULT_EXTRA_TOP_K))
    max_chars = int(os.getenv("EVIDENCE_MAX_SENTENCE_CHARS", DEFAULT_MAX_SENTENCE_CHARS))

    stores = FeverStores(base_rows) if dataset == "FEVER" else AveritecStores(base_rows)
    modes = [False] if dataset == "FEVER" else metadata_modes
    report = []
    try:
        for condition in conditions:
            rows, path = _load_rows(dataset, condition, standard_path)
            if rows is None:
                logger.warning(f"[{dataset}] {condition}: {path} not found, skipped.")
                continue
            for use_meta in modes:
                started = time.time()
                manager.use_metadata = use_meta if dataset == "AVERITEC" else None
                out_path = pool_path(dataset, condition, use_meta)
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                sizes, kinds, empty, too_long = [], Counter(), 0, 0
                stuffing_limit = int(os.getenv("PROMPT_STUFFING_MAX_CHARS", "20000"))
                with open(out_path + ".tmp", "w", encoding="utf-8") as out:
                    for row in rows:
                        query = (
                            manager.build_search_query(row)
                            if use_meta
                            else (row.get("claim") or "")
                        )
                        pool = pool_for_row(row, stores, query, top_k, extra_top_k, max_chars)
                        sizes.append(len(pool))
                        empty += not pool
                        too_long += sum(len(i["text"]) + 1 for i in pool) > stuffing_limit
                        kinds.update(item["kind"] for item in pool)
                        out.write(
                            json.dumps(
                                {
                                    "internal_id": str(row["internal_id"]),
                                    "query": query,
                                    "sentences": pool,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                os.replace(out_path + ".tmp", out_path)
                with open(stamp_path(out_path), "w", encoding="utf-8") as f:
                    json.dump({**pool_stamp(path), "claims": len(rows)}, f, indent=2)
                stats = {
                    "dataset": dataset,
                    "condition": condition,
                    "metadata": bool(use_meta),
                    "claims": len(rows),
                    "empty_pools": int(empty),
                    # pools PromptStuffing cannot pass whole (it drops their last sentences)
                    "over_prompt_stuffing_limit": int(too_long),
                    "mean_sentences": round(sum(sizes) / max(len(sizes), 1), 1),
                    "by_kind": dict(kinds),
                    "file": out_path,
                }
                report.append(stats)
                logger.info(f"{stats} ({time.time() - started:.0f}s)")
    finally:
        stores.close()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the evidence pools.")
    parser.add_argument("--datasets", nargs="+", default=["FEVER", "AVERITEC"])
    parser.add_argument("--conditions", nargs="+", default=list(ALL_CONDITIONS))
    parser.add_argument(
        "--metadata",
        choices=["off", "on", "both"],
        default="both",
        help="AVeriTeC only: build pools for the plain claim, the metadata query, or both",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="build nothing; exit 0 if the pools are up to date, 2 if some are "
        "missing, 3 if some were built with other settings or another dataset file",
    )
    args = parser.parse_args(argv)
    modes = {"off": [False], "on": [True], "both": [False, True]}[args.metadata]

    if args.check:
        missing, stale = check_pools([d.upper() for d in args.datasets], args.conditions, modes)
        for path in missing:
            print(f"missing: {path}")
        for path in stale:
            print(f"out of date: {path}")
        sys.exit(3 if stale else 2 if missing else 0)

    report = []
    for dataset in args.datasets:
        report += build_for_dataset(dataset.upper(), args.conditions, modes)

    print("\nEvidence pools:")
    for r in report:
        meta = " +meta" if r["metadata"] else ""
        print(
            f"  {r['dataset']:9}{r['condition'] + meta:18} claims={r['claims']:<5}"
            f" empty={r['empty_pools']:<4} cut={r['over_prompt_stuffing_limit']:<4}"
            f" mean={r['mean_sentences']:<5} {r['by_kind']}"
        )
    return report


if __name__ == "__main__":
    main()
