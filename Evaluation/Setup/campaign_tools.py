"""Small commands used by run_campaign.sh.

    python -m Evaluation.Setup.campaign_tools dataset-path FEVER noisy
    python -m Evaluation.Setup.campaign_tools expected FEVER
    python -m Evaluation.Setup.campaign_tools status --db X.db --system SparseRAG \\
        --environment controlled --dataset FEVER --condition noisy --metadata none --expected 500 [--reset-partial]

`status` prints one word for an experiment cell (system, environment, dataset,
condition, metadata mode): done (at least the expected rows), partial, or empty. With
--reset-partial the rows of a partial cell are deleted, so the cell can be run
again from the start without duplicates.
"""

import argparse
import json
import os
import sqlite3
import sys

import dotenv

dotenv.load_dotenv("key.env", override=False)


def standard_path(dataset):
    if dataset == "FEVER":
        return os.getenv("FEVER_DATASET_PATH", "Datasets/FEVER/fever_dev_dataset.jsonl")
    return os.getenv("AVERITEC_DATASET_PATH", "Datasets/AVERITEC/averitec_dev_dataset.json")


def dataset_path(dataset, condition):
    if condition == "standard":
        return standard_path(dataset)
    from Evaluation.Setup.generate_robustness_datasets import robustness_path

    return robustness_path(dataset, condition)


def expected_claims(dataset):
    path = standard_path(dataset)
    with open(path, encoding="utf-8") as f:
        n = sum(1 for line in f if line.strip()) if dataset == "FEVER" else len(json.load(f))
    limit = os.getenv("EXPERIMENT_MAX_CLAIMS", "").strip()
    return min(n, int(limit)) if limit.isdigit() and int(limit) > 0 else n


def status(db, system, environment, dataset, condition, metadata, expected, reset_partial=False):
    if not os.path.exists(db):
        return "empty"
    conn = sqlite3.connect(db)
    try:
        if not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='experiments'"
        ).fetchone():
            return "empty"
        where = "system_type = ? AND environment = ? AND dataset_name = ? AND experiment_type = ?"
        params = [system, environment, dataset, condition]
        if metadata == "none":
            where += " AND use_metadata IS NULL"
        else:
            where += " AND use_metadata = ?"
            params.append(1 if metadata == "on" else 0)
        n = conn.execute(f"SELECT COUNT(*) FROM experiments WHERE {where}", params).fetchone()[0]
        if n == 0:
            return "empty"
        if n >= expected:
            return "done"
        if reset_partial:
            conn.execute(f"DELETE FROM experiments WHERE {where}", params)
            conn.commit()
        return "partial"
    finally:
        conn.close()


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("dataset-path")
    p.add_argument("dataset")
    p.add_argument("condition")
    p = sub.add_parser("expected")
    p.add_argument("dataset")
    p = sub.add_parser("status")
    p.add_argument("--db", required=True)
    p.add_argument("--system", required=True)
    p.add_argument("--environment", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--condition", required=True)
    p.add_argument("--metadata", choices=["none", "on", "off"], required=True)
    p.add_argument("--expected", type=int, required=True)
    p.add_argument("--reset-partial", action="store_true")
    a = parser.parse_args(argv)

    if a.command == "dataset-path":
        print(dataset_path(a.dataset.upper(), a.condition))
    elif a.command == "expected":
        try:
            print(expected_claims(a.dataset.upper()))
        except FileNotFoundError as e:
            sys.exit(f"Dataset file not found: {e.filename} (see RUNBOOK.md, step 2)")
    else:
        print(status(a.db, a.system, a.environment, a.dataset, a.condition, a.metadata, a.expected, a.reset_partial))


if __name__ == "__main__":
    main()
