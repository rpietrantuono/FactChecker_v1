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


@pytest.mark.xfail(
    strict=True,
    reason="OPEN ISSUE: the AVeriTeC 'conflicting' set adds 'conflict_ids', but no "
    "controlled runner reads it, so that condition is identical to 'standard'.",
)
def test_every_perturbation_field_is_read_by_the_controlled_runners():
    import pathlib

    runners = pathlib.Path("Evaluation/Runners/Controlled").glob("run_*.py")
    for runner in runners:
        source = runner.read_text(encoding="utf-8")
        assert "noisy_ids" in source and "conflict_ids" in source, runner.name
