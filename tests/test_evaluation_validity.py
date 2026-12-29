"""Checks for the evaluation fixes. Run with:  python -m pytest tests/ -q
They use small synthetic data: no dataset, LLM or Neo4j is needed."""

import copy
import random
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


def _fever_claims(n=12):
    claims = []
    for i in range(n):
        label = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"][i % 3]
        page = None if label == "NOT ENOUGH INFO" else f"Page_{i}"
        claims.append(
            {"claim": f"claim {i}", "label": label, "internal_id": str(i),
             "evidence": [[[i, i, page, 0 if page else None]]]}
        )
    return claims


@pytest.fixture
def generator(monkeypatch):
    gen = pytest.importorskip("Evaluation.Setup.generate_robustness_datasets")
    saved = {}
    monkeypatch.setattr(gen, "save_dataset", lambda data, name, ds: saved.__setitem__(name, data))
    gen.saved = saved
    return gen


def test_generators_do_not_modify_the_base_claims(generator):
    random.seed(1)
    base = _fever_claims()
    original = copy.deepcopy(base)
    generator.generate_missing_dataset(base, "FEVER")
    generator.generate_noisy_dataset(base, "FEVER")
    generator.generate_conflicting_dataset(base, "FEVER")
    assert base == original


def test_noise_is_three_blocks_of_other_claims_and_does_not_accumulate(generator):
    random.seed(1)
    base = _fever_claims()
    generator.generate_noisy_dataset(base, "FEVER")
    for row, src in zip(generator.saved["noisy"], base):
        assert row["evidence"][:1] == src["evidence"]          # own evidence kept
        assert len(row["evidence"]) == 4                       # + exactly 3 blocks
        pages = [ev[2] for block in row["evidence"][1:] for ev in block]
        assert all(p is not None for p in pages)                # noise is real text
        assert src["evidence"][0][0][2] not in pages            # never its own page


def test_conflicting_is_built_on_clean_claims(generator):
    random.seed(1)
    base = _fever_claims()
    generator.generate_noisy_dataset(base, "FEVER")
    generator.generate_conflicting_dataset(base, "FEVER")
    for row in generator.saved["conflicting"]:
        expected = 1 if row["label"] == "NOT ENOUGH INFO" else 2
        assert len(row["evidence"]) == expected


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


def test_every_perturbation_field_is_read_by_the_controlled_runners():
    """All controlled runners load AVeriTeC evidence through the same function."""
    import pathlib

    runners = list(pathlib.Path("Evaluation/Runners/Controlled").glob("run_*.py"))
    assert len(runners) == 4
    for runner in runners:
        source = runner.read_text(encoding="utf-8")
        assert "collect_averitec_sentences(averitec_retriever, data)" in source, runner.name
        assert "get_evidence_for_claim" not in source, runner.name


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


def _averitec_claims(n=8):
    labels = ["Supported", "Refuted", "Not Enough Evidence", "Conflicting Evidence/Cherrypicking"]
    return [{"claim": f"c{i}", "label": labels[i % 4], "internal_id": str(i)} for i in range(n)]


def test_averitec_perturbations_keep_the_claim_identity(generator):
    from Evaluation.Utils.evidence import averitec_store_ids

    random.seed(1)
    base = _averitec_claims()
    generator.generate_missing_dataset(base, "AVERITEC")
    generator.generate_noisy_dataset(base, "AVERITEC")
    generator.generate_conflicting_dataset(base, "AVERITEC")

    for name in ("missing", "noisy", "conflicting"):
        assert [r["internal_id"] for r in generator.saved[name]] == [r["internal_id"] for r in base]

    assert all(averitec_store_ids(r) == [] for r in generator.saved["missing"])
    for r in generator.saved["noisy"]:
        ids = averitec_store_ids(r)
        assert ids[0] == r["internal_id"] and len(ids) == 4 and r["internal_id"] not in ids[1:]
    for r in generator.saved["conflicting"]:
        ids = averitec_store_ids(r)
        expected = 2 if r["label"] in ("Supported", "Refuted") else 1
        assert ids[0] == r["internal_id"] and len(ids) == expected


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
