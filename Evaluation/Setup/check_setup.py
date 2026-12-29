"""Checks that everything a campaign needs is in place, before spending GPU time.

    python -m Evaluation.Setup.check_setup --datasets FEVER AVERITEC --systems sparse foxai

Exit code 0 = ready, 1 = at least one problem (each printed with what to do).
"""

import argparse
import importlib
import json
import os
import socket
import sqlite3
import sys
from collections import Counter
from urllib.parse import urlparse

import dotenv

dotenv.load_dotenv("key.env", override=False)

problems, notes = [], []


def ok(message):
    print(f"  ok    {message}")


def problem(message):
    problems.append(message)
    print(f"  FAIL  {message}")


def note(message):
    notes.append(message)
    print(f"  note  {message}")


def check_fever():
    print("FEVER")
    path = os.getenv("FEVER_DATASET_PATH", "Datasets/FEVER/fever_dev_dataset.jsonl")
    if not os.path.exists(path):
        return problem(f"dataset not found: {path} (set FEVER_DATASET_PATH in key.env)")
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if any("evidence_ids" in r or "noisy_ids" in r for r in rows):
        return problem(f"{path} is a perturbed file: FEVER_DATASET_PATH must be the standard dataset")
    ok(f"{len(rows)} claims, labels {dict(Counter(r['label'] for r in rows))}")

    db = os.getenv("FEVER_WIKIPEDIA_DB_PATH", "Datasets/FEVER/fever_wiki.db")
    if not os.path.exists(db):
        return problem(f"Wikipedia database not found: {db} (run Evaluation.Setup.build_fever_db)")
    conn = sqlite3.connect(f"file:{os.path.abspath(db)}?mode=ro", uri=True)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "wiki_articles" not in tables:
        problem("table wiki_articles missing (run Evaluation.Setup.build_fever_db)")
    else:
        pages = [ev[2] for r in rows[:100] for s in r.get("evidence") or [] for ev in s if ev[2]]
        found = sum(
            conn.execute("SELECT 1 FROM wiki_articles WHERE page_id = ?", (p,)).fetchone() is not None
            for p in pages
        )
        if pages and found < 0.95 * len(pages):
            problem(f"only {found}/{len(pages)} gold pages of the first 100 claims are in the database")
        else:
            ok(f"gold pages found in the Wikipedia database ({found}/{len(pages)} checked)")
    if "wiki_fts" not in tables:
        note("table wiki_fts missing: NEI claims will get no evidence "
             "(run Evaluation.Setup.setup_bm25_index to build it)")
    else:
        ok("full-text index present")
    conn.close()


def check_averitec():
    print("AVeriTeC")
    path = os.getenv("AVERITEC_DATASET_PATH", "Datasets/AVERITEC/averitec_dev_dataset.json")
    if not os.path.exists(path):
        return problem(f"dataset not found: {path} (set AVERITEC_DATASET_PATH in key.env)")
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    if any("evidence_ids" in r or "noisy_ids" in r for r in rows):
        return problem(f"{path} is a perturbed file: AVERITEC_DATASET_PATH must be the standard dataset")
    ok(f"{len(rows)} claims, labels {dict(Counter(r['label'] for r in rows))}")

    store = os.getenv("AVERITEC_KNOWLEDGE_STORE_PATH", "Datasets/AVERITEC/dev_knowledge_store")
    if not os.path.isdir(store):
        return problem(f"knowledge store folder not found: {store}")
    present = sum(os.path.exists(os.path.join(store, f"{i}.json")) for i in range(len(rows)))
    if present < 0.9 * len(rows):
        problem(f"only {present}/{len(rows)} knowledge-store files found in {store} "
                "(files must be named 0.json, 1.json, ...)")
    else:
        ok(f"knowledge store files: {present}/{len(rows)}")


def check_modules(systems):
    print("Python packages")
    needed = ["rank_bm25", "langchain_core", "pandas", "numpy", "requests"]
    if "hybrid" in systems:
        needed += ["langchain", "langchain_community", "langchain_huggingface"]
    if "foxai" in systems:
        needed += ["langchain_neo4j", "py2neo", "langchain_huggingface", "networkx", "matplotlib"]
    failed = 0
    for name in needed:
        try:
            importlib.import_module(name)
        except Exception as e:
            failed += 1
            problem(f"cannot import {name}: {e}")
    if not failed:
        ok("all required packages import")


def check_model_server():
    print("Model server")
    import requests

    host = os.getenv("LLAMACPP_HOST", "127.0.0.1")
    port = os.getenv("LLM_MODEL_PORT", "8080")
    url = f"http://{host}:{port}/health"
    try:
        requests.get(url, timeout=10).raise_for_status()
        ok(f"{url} answers (model name stored with results: {os.getenv('LLM_MODEL_ALIAS')})")
    except Exception as e:
        problem(f"model server not reachable at {url}: {e}")


def check_neo4j():
    print("Neo4j (needed by FoxAI)")
    uri = os.getenv("NEO4J_URI")
    if not uri:
        return problem("NEO4J_URI is not set")
    for name in ("NEO4J_USERNAME", "NEO4J_PASSWORD"):
        if name not in os.environ:
            problem(f"{name} is not set (it may be empty, but it must exist)")
    parsed = urlparse(uri)
    try:
        socket.create_connection((parsed.hostname, parsed.port or 7687), timeout=5).close()
        ok(f"{uri} accepts connections")
    except OSError as e:
        problem(f"Neo4j not reachable at {uri}: {e}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["FEVER", "AVERITEC"])
    parser.add_argument("--systems", nargs="+", default=["llm_only", "prompt_stuffing", "sparse", "hybrid", "foxai"])
    parser.add_argument("--skip-services", action="store_true", help="check only files and packages")
    args = parser.parse_args(argv)

    if "FEVER" in [d.upper() for d in args.datasets]:
        check_fever()
    if "AVERITEC" in [d.upper() for d in args.datasets]:
        check_averitec()
    check_modules(args.systems)
    if not args.skip_services:
        check_model_server()
        if "foxai" in args.systems:
            check_neo4j()
        if "hybrid" in args.systems or "foxai" in args.systems:
            for name in ("EMBEDDING_MODEL_NAME", "EMBEDDING_CACHE_DIR"):
                if not os.getenv(name):
                    problem(f"{name} is not set (needed by HybridRAG and FoxAI)")

    print(f"\n{'READY' if not problems else 'NOT READY'}: {len(problems)} problem(s), {len(notes)} note(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
