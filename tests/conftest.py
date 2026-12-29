"""Shared fixtures: a tiny but complete workspace in the real file formats."""

import json
import pathlib
import sqlite3
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIXTURES = pathlib.Path(__file__).parent / "fixtures"

# Twelve FEVER-style claims over six made-up pages. Claims 0-7 cite a page,
# claims 8-11 are NEI (no page), as in the real dataset.
PAGES = {
    f"Town_{name}": [
        f"{name} is a town in the north of the country .",
        f"{name} was founded in {1800 + i * 10} by settlers .",
        f"The river Arda crosses {name} from east to west .",
        f"{name} has a population of {i + 3} thousand people .",
        f"The main industry of {name} is glass making .",
    ]
    for i, name in enumerate(["Alba", "Brema", "Corvo", "Duna", "Elmo", "Faro"])
}


def fever_rows():
    rows = []
    names = list(PAGES)
    for i in range(8):
        page = names[i % 6]
        label = "SUPPORTS" if i % 2 == 0 else "REFUTES"
        town = page.split("_")[1]
        claim = f"{town} was founded by settlers." if label == "SUPPORTS" else f"{town} was founded by monks."
        rows.append({"id": 1000 + i, "label": label, "claim": claim, "evidence": [[[i, i, page, 1]]]})
    for i in range(8, 12):
        rows.append(
            {"id": 1000 + i, "label": "NOT ENOUGH INFO", "claim": f"Glass making in Alba started in year {i}.",
             "evidence": [[[i, None, None, None]]]}
        )
    return rows


def build_wiki_db(path):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE wiki_articles (page_id TEXT PRIMARY KEY, lines TEXT)")
    for page, sentences in PAGES.items():
        lines = "\n".join(f"{n}\t{s}\tlink" for n, s in enumerate(sentences))
        conn.execute("INSERT INTO wiki_articles VALUES (?, ?)", (page, lines))
    conn.execute("CREATE VIRTUAL TABLE wiki_fts USING fts5(page_id, lines, tokenize = 'porter')")
    conn.execute("INSERT INTO wiki_fts (page_id, lines) SELECT page_id, lines FROM wiki_articles")
    conn.commit()
    conn.close()


def build_knowledge_store(folder, claims):
    """One JSON Lines file per claim, like the AVeriTeC knowledge store."""
    folder.mkdir(parents=True, exist_ok=True)
    for i, claim in enumerate(claims):
        answers = [a["answer"] for q in claim.get("questions", []) for a in q.get("answers", []) if a.get("answer")]
        filler = [f"Background sentence {k} of the page retrieved for claim {i}." for k in range(40)]
        with open(folder / f"{i}.json", "w", encoding="utf-8") as f:
            f.write(json.dumps({"url": f"https://example.org/{i}/a", "url2text": answers + filler[:20]}) + "\n")
            f.write(json.dumps({"url": f"https://example.org/{i}/b", "url2text": filler[20:]}) + "\n")


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Datasets, wiki database, knowledge store and all paths set in the environment."""
    fever_dir = tmp_path / "Datasets" / "FEVER"
    averitec_dir = tmp_path / "Datasets" / "AVERITEC"
    fever_dir.mkdir(parents=True)
    averitec_dir.mkdir(parents=True)

    with open(fever_dir / "fever_dev_dataset.jsonl", "w", encoding="utf-8") as f:
        for row in fever_rows():
            f.write(json.dumps(row) + "\n")
    build_wiki_db(fever_dir / "fever_wiki.db")

    claims = json.loads((FIXTURES / "averitec_dev_sample.json").read_text(encoding="utf-8"))
    (averitec_dir / "averitec_dev_dataset.json").write_text(json.dumps(claims), encoding="utf-8")
    build_knowledge_store(averitec_dir / "dev_knowledge_store", claims)

    env = {
        "FEVER_DATASET_PATH": fever_dir / "fever_dev_dataset.jsonl",
        "FEVER_ROBUSTNESS_DIR": fever_dir / "Robustness",
        "FEVER_WIKIPEDIA_DB_PATH": fever_dir / "fever_wiki.db",
        "FEVER_POOLS_DIR": fever_dir / "Pools",
        "AVERITEC_DATASET_PATH": averitec_dir / "averitec_dev_dataset.json",
        "AVERITEC_ROBUSTNESS_DIR": averitec_dir / "Robustness",
        "AVERITEC_KNOWLEDGE_STORE_PATH": averitec_dir / "dev_knowledge_store",
        "AVERITEC_POOLS_DIR": averitec_dir / "Pools",
        "SQLDB_PATH": tmp_path / "Outputs" / "fact_checker.db",
        "GRAPHS_PATH": tmp_path / "Outputs" / "graphs",
        "EXPERIMENTS_EVIDENCES_PATH": tmp_path / "Outputs" / "evidence",
        "EXPERIMENT_RANDOM_SEED": "42",
        "LOG_FILE": tmp_path / "test.log",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    for key in ("EXPERIMENT_MAX_CLAIMS", "EXPERIMENT_TYPE", "AVERITEC_USE_METADATA"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path
