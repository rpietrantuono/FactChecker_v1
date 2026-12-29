"""Checks for the evaluation fixes. Run with:  python -m pytest tests/ -q
They use small synthetic data: no dataset, LLM or Neo4j is needed."""

import sqlite3

import pytest

from Evaluation.Utils.labels import INVALID_LABEL, normalize_label


@pytest.mark.parametrize(
    "raw, dataset, expected",
    [
        ("Conflicting Evidence/Cherry-picking", "AVERITEC", "CONFLICTING EVIDENCE/CHERRYPICKING"),
        ("Conflicting Evidence/Cherrypicking", "AVERITEC", "CONFLICTING EVIDENCE/CHERRYPICKING"),
        ("[Refuted]", "AVERITEC", "REFUTED"),
        ("**Not Enough Evidence**", "AVERITEC", "NOT ENOUGH EVIDENCE"),
        ("supported.", "AVERITEC", "SUPPORTED"),
        ("NOT ENOUGH INFO", "FEVER", "NOT ENOUGH INFO"),
        ("Refutes", "FEVER", "REFUTES"),
        ("Supported or Refuted", "AVERITEC", INVALID_LABEL),
        ("Error", "FEVER", INVALID_LABEL),
        ("", "FEVER", INVALID_LABEL),
        (None, "AVERITEC", INVALID_LABEL),
    ],
)
def test_normalize_label(raw, dataset, expected):
    assert normalize_label(raw, dataset) == expected


def _make_db(path, rows):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE claims (id TEXT PRIMARY KEY, text TEXT)")
    conn.execute(
        """CREATE TABLE experiments (id TEXT PRIMARY KEY, claim_id TEXT,
           predicted_label TEXT, ground_truth TEXT, system_type TEXT, environment TEXT,
           dataset_name TEXT, experiment_type TEXT, use_metadata BOOLEAN,
           calls_preprocessor INTEGER, calls_retrieval INTEGER, calls_generation INTEGER,
           error_details TEXT)"""
    )
    for i, (system, claim, gold, pred, calls) in enumerate(rows):
        conn.execute("INSERT INTO claims VALUES (?, ?)", (f"c{i}", claim))
        conn.execute(
            "INSERT INTO experiments VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (f"e{i}", f"c{i}", pred, gold, system, "controlled", "AVERITEC",
             "standard", 0, calls, calls, calls, None),
        )
    conn.commit()
    conn.close()


def test_report_on_a_known_table(tmp_path):
    pytest.importorskip("pandas")
    from Evaluation.Analysis.effectiveness_report import build_report

    gold = ["Refuted"] * 6 + ["Supported"] * 2 + ["Conflicting Evidence/Cherrypicking", "Not Enough Evidence"]
    pred_a = ["Refuted"] * 6 + ["Supported", "Refuted", "Conflicting Evidence/Cherry-picking", "Error"]
    pred_b = ["Not Enough Evidence"] * 10
    rows = []
    for rep in range(2):  # two replicates of each claim
        for j, g in enumerate(gold):
            rows.append(("A", f"claim {j}", g, pred_a[j], 1))
            rows.append(("B", f"claim {j}", g, pred_b[j], 0))
    db = tmp_path / "t.db"
    _make_db(db, rows)
    out = build_report(str(db), str(tmp_path / "out"))

    s = out["summary.csv"].set_index("system_type")
    assert s.loc["A", "n_claims"] == 10 and s.loc["A", "n_rows"] == 20
    assert s.loc["A", "accuracy"] == pytest.approx(0.8)          # hyphenated verdict counts
    assert s.loc["A", "majority_accuracy"] == pytest.approx(0.6)
    assert s.loc["A", "majority_label"] == "REFUTED"
    assert s.loc["A", "error_rate"] == pytest.approx(0.1)
    assert s.loc["A", "invalid_rate"] == pytest.approx(0.1)
    assert s.loc["B", "abstention_rate"] == pytest.approx(1.0)
    assert s.loc["B", "accuracy"] == pytest.approx(0.1)
    assert s.loc["B", "no_llm_call_rate"] == pytest.approx(1.0)
    assert s.loc["A", "accuracy_ci_low"] <= 0.8 <= s.loc["A", "accuracy_ci_high"]

    pc = out["per_class.csv"]
    conf = pc[(pc.system_type == "A") & (pc.class_label == "CONFLICTING EVIDENCE/CHERRYPICKING")].iloc[0]
    assert conf["recall"] == pytest.approx(1.0) and conf["support"] == 2

    d = out["paired_differences.csv"].iloc[0]
    assert d["n_shared_claims"] == 10
    assert d["difference_a_minus_b"] == pytest.approx(0.7)
    assert d["ci_excludes_zero"]


def test_report_reads_a_folder_of_databases(tmp_path):
    pytest.importorskip("pandas")
    from Evaluation.Analysis.effectiveness_report import build_report

    rows = [("A", f"claim {j}", "Refuted", "Refuted", 1) for j in range(4)]
    (tmp_path / "dbs").mkdir()
    _make_db(tmp_path / "dbs" / "q1.db", rows)
    _make_db(tmp_path / "dbs" / "q3.db", rows[:2])
    out = build_report(str(tmp_path / "dbs"), str(tmp_path / "out"))
    s = out["summary.csv"].set_index("source_db")
    assert s.loc["q1", "n_claims"] == 4 and s.loc["q3", "n_claims"] == 2


class _FakeRetriever:
    def get_evidence_for_claim(self, store_id):
        return [] if store_id == "empty" else [f"sentence of {store_id}"]


@pytest.mark.parametrize(
    "row, expected",
    [
        ({"internal_id": "7"}, ["sentence of 7"]),
        ({"internal_id": "7", "noisy_ids": ["1", "2"]}, ["sentence of 7", "sentence of 1", "sentence of 2"]),
        ({"internal_id": "7", "conflict_ids": ["9"]}, ["sentence of 7", "sentence of 9"]),
        ({"internal_id": "7", "evidence_ids": []}, []),
        ({"internal_id": "7", "evidence_ids": ["3"]}, ["sentence of 3"]),
        ({"internal_id": "empty"}, []),
    ],
)
def test_averitec_evidence_follows_the_dataset_fields(row, expected):
    from Evaluation.Utils.evidence import collect_averitec_sentences

    assert collect_averitec_sentences(_FakeRetriever(), row) == expected


def test_experiment_records_claim_id_and_run_configuration(tmp_path, monkeypatch):
    """Also covers a database created before the new columns existed."""
    entities = pytest.importorskip("Database.data_entities")
    db_file = tmp_path / "old.db"
    conn = sqlite3.connect(db_file)
    conn.execute(
        """CREATE TABLE experiments (id TEXT PRIMARY KEY, claim_id TEXT,
           predicted_label TEXT, ground_truth TEXT, system_type TEXT, environment TEXT,
           dataset_name TEXT, experiment_type TEXT, use_metadata BOOLEAN,
           latency_preprocessor REAL, latency_retrieval REAL, latency_generation REAL,
           tokens_preprocessor INTEGER, tokens_retrieval INTEGER, tokens_generation INTEGER,
           calls_preprocessor INTEGER, calls_retrieval INTEGER, calls_generation INTEGER,
           error_details TEXT, evidence_log_path TEXT)"""
    )
    conn.commit()
    conn.close()

    monkeypatch.setenv("SQLDB_PATH", str(db_file))
    monkeypatch.setenv("GRAPHS_PATH", str(tmp_path / "graphs"))
    monkeypatch.setenv("EXPERIMENTS_EVIDENCES_PATH", str(tmp_path / "evidence"))
    monkeypatch.setenv("EXPERIMENT_QUARTER", "q1")
    monkeypatch.setenv("EXPERIMENT_REPLICATE", "3")
    monkeypatch.setenv("LLM_MODEL_ALIAS", "llama33-70b")
    monkeypatch.delenv("LLM_MODEL_NAME", raising=False)
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", "bge-base")

    for _ in range(2):  # second insert: columns already there
        entities.Experiment(
            claim_id="uuid-1", predicted_label="Refuted", ground_truth="Refuted",
            latencies={}, tokens={}, calls={}, evidence_data={},
            system_type="PromptStuffing", environment="controlled",
            dataset_name="AVERITEC", experiment_type="standard",
            dataset_claim_id=42,
        )

    conn = sqlite3.connect(db_file)
    rows = conn.execute(
        "SELECT dataset_claim_id, quarter, llm_model, embedding_model, replicate FROM experiments"
    ).fetchall()
    conn.close()
    assert rows == [("42", "q1", "llama33-70b", "bge-base", 3)] * 2


def test_summarizer_does_not_overwrite_the_launcher_settings(tmp_path, monkeypatch):
    """FoxAI builds a Summarizer after the launcher has set the cell's paths.
    Loading key.env there must not replace them: otherwise FoxAI would write to
    the database named in key.env instead of the replicate's one."""
    import os

    import pytest

    pytest.importorskip("langchain_core")
    from Preprocessor.summarizer import Summarizer

    env_file = tmp_path / "key.env"
    env_file.write_text("SQLDB_PATH=from_key_env.db\nLLM_MODEL_ALIAS=model-in-key-env\n")
    monkeypatch.setenv("SQLDB_PATH", "replicate.db")
    monkeypatch.setenv("LLM_MODEL_ALIAS", "model-of-the-campaign")
    summarizer = Summarizer(env_file=str(env_file))
    assert os.environ["SQLDB_PATH"] == "replicate.db"
    assert summarizer.model_alias == "model-of-the-campaign"
