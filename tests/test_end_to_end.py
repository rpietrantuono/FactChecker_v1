"""End-to-end run of the runners that need only the model server.

A stand-in server answers the verdict prompts, so this exercises the real
runner code: dataset loading, evidence pools, the no-evidence rule, verdict
parsing, the database schema and the report. HybridRAG (embedding model) and
FoxAI (Neo4j, NER) need the real services and are not covered here.
"""

import json
import os
import pathlib
import sqlite3
import subprocess
import sys
import threading

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from fake_llm_server import serve  # noqa: E402

pytest.importorskip("langchain_core")
PORT = 8765


@pytest.fixture
def llm_server():
    # The fake model abstains whenever the evidence mentions "Background sentence",
    # i.e. on AVeriTeC pools made only of filler text.
    server = serve(PORT, abstain_on="")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()


def _run(module, env, cwd):
    result = subprocess.run(
        [sys.executable, "-m", module], cwd=cwd, env=env, capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    return result


def test_campaign_on_the_sample_workspace(workspace, llm_server):
    env = dict(os.environ)
    env.update(
        PYTHONPATH=str(ROOT),
        LLM_MODEL_PORT=str(PORT),
        LLM_MODEL_ALIAS="fake-model",
        EMBEDDING_MODEL_NAME="none",
        EXPERIMENT_QUARTER="q1",
        EXPERIMENT_REPLICATE="1",
        EVIDENCE_TOP_K="6",
        EVIDENCE_EXTRA_TOP_K="2",
        RETRIEVAL_TOP_N="3",
    )
    cwd = str(ROOT)

    _run("init_db", env, cwd)
    _run("Evaluation.Setup.generate_robustness_datasets", env, cwd)
    _run("Evaluation.Setup.build_evidence_pools", env, cwd)

    from Evaluation.Setup.generate_robustness_datasets import robustness_path

    runs = 0
    for dataset in ("FEVER", "AVERITEC"):
        standard = env["FEVER_DATASET_PATH"] if dataset == "FEVER" else env["AVERITEC_DATASET_PATH"]
        for condition in ("standard", "noisy", "irrelevant", "missing"):
            cell = dict(env, EXPERIMENT_ACTIVE_DATASET=dataset, EXPERIMENT_TYPE=condition)
            path = standard if condition == "standard" else robustness_path(dataset, condition)
            cell["FEVER_DATASET_PATH" if dataset == "FEVER" else "AVERITEC_DATASET_PATH"] = str(path)
            if dataset == "AVERITEC":
                cell["AVERITEC_USE_METADATA"] = "False"
            _run("Evaluation.Runners.Controlled.run_baseline_prompt_stuffing", cell, cwd)
            _run("Evaluation.Runners.Controlled.run_baseline_sparse", cell, cwd)
            runs += 2
            if condition == "standard":
                _run("Evaluation.Runners.ClosedBook.run_baseline_llm_only", cell, cwd)
                runs += 1

    conn = sqlite3.connect(env["SQLDB_PATH"])
    rows = conn.execute(
        """SELECT system_type, dataset_name, experiment_type, COUNT(*),
                  COUNT(DISTINCT dataset_claim_id), SUM(predicted_label = 'Error'),
                  SUM(calls_generation), MIN(quarter), MIN(replicate), MIN(llm_model)
           FROM experiments GROUP BY 1, 2, 3"""
    ).fetchall()
    conn.close()

    assert len(rows) == runs
    for system, dataset, condition, n, distinct, errors, calls, quarter, replicate, model in rows:
        expected = 12 if dataset == "FEVER" else 20
        assert (n, distinct, errors) == (expected, expected, 0), (system, dataset, condition)
        assert (quarter, replicate, model) == ("q1", 1, "fake-model")
        if condition == "missing":
            assert calls == 0, "no evidence: nobody calls the model"
        else:
            assert calls == expected, (system, dataset, condition, calls)

    from Evaluation.Analysis.effectiveness_report import build_report

    out = build_report(env["SQLDB_PATH"], str(workspace / "report"))
    summary = out["summary.csv"]
    missing = summary[summary.experiment_type == "missing"]
    assert (missing.accuracy == 1.0).all() and (missing.no_llm_call_rate == 1.0).all()
    # The fake model never abstains, so on "irrelevant" (gold = not enough evidence) it is always wrong.
    irrelevant = summary[summary.experiment_type == "irrelevant"]
    assert (irrelevant.accuracy == 0.0).all() and (irrelevant.abstention_rate == 0.0).all()
    assert not out["paired_differences.csv"].empty


def _campaign(conf, env, *options):
    return subprocess.run(
        ["bash", str(ROOT / "run_campaign.sh"), str(conf), *options],
        env=env, capture_output=True, text=True, timeout=600,
    )


def test_launcher_runs_resumes_and_refuses_stale_pools(workspace):
    """run_campaign.sh on the sample workspace: it starts the model server,
    prepares datasets and pools, fills one database per replicate, skips what is
    done, reruns an interrupted cell, and stops if the pools no longer match."""
    port = PORT + 1
    out_root = workspace / "runs"
    conf = workspace / "test.conf"
    conf.write_text(
        f'''
CAMPAIGN_NAME="test"
QUARTER="q1"
LLM_MODEL_ALIAS="fake-model"
LLM_MODEL_PORT="{port}"
EMBEDDING_MODEL_NAME="none"
START_LLM_SERVER_CMD="{sys.executable} {ROOT / 'tests' / 'fake_llm_server.py'} --port {port}"
DATASETS="FEVER AVERITEC"
CONDITIONS="standard noisy irrelevant"
METADATA_MODES="False"
REPLICATES="1 2"
SYSTEMS="llm_only prompt_stuffing sparse"
EVIDENCE_TOP_K=6
EVIDENCE_EXTRA_TOP_K=2
RETRIEVAL_TOP_N=3
OUTPUT_ROOT="{out_root}"
''',
        encoding="utf-8",
    )
    env = dict(os.environ, PYTHON=sys.executable)

    first = _campaign(conf, env)
    assert first.returncode == 0, first.stdout[-3000:] + first.stderr[-2000:]
    # per replicate: 2 datasets x (3 systems on standard + 2 controlled systems on 2 perturbed conditions)
    assert "28 cells run, 0 already done, 0 failed" in first.stdout

    for replicate in (1, 2):
        conn = sqlite3.connect(out_root / "q1" / f"rep_{replicate}" / "fact_checker.db")
        cells = conn.execute(
            "SELECT COUNT(*), MIN(replicate), MAX(replicate), SUM(predicted_label = 'Error') FROM experiments"
        ).fetchone()
        conn.close()
        assert cells == (7 * 12 + 7 * 20, replicate, replicate, 0)
    assert not (out_root / ".campaign.lock").exists()

    # Nothing left to do.
    again = _campaign(conf, env)
    assert "0 cells run, 28 already done, 0 failed" in again.stdout

    # An interrupted cell (some rows missing) is run again from its start, alone.
    db = out_root / "q1" / "rep_2" / "fact_checker.db"
    conn = sqlite3.connect(db)
    conn.execute(
        """DELETE FROM experiments WHERE id IN (SELECT id FROM experiments
           WHERE system_type = 'SparseRAG' AND dataset_name = 'FEVER' AND experiment_type = 'noisy' LIMIT 5)"""
    )
    conn.commit()
    conn.close()
    dry = _campaign(conf, env, "--dry-run")
    assert dry.stdout.count("partial") == 1 and "27 of 28 cells done" in dry.stdout
    resumed = _campaign(conf, env)
    assert "1 cells run, 27 already done, 0 failed" in resumed.stdout
    conn = sqlite3.connect(db)
    n = conn.execute(
        "SELECT COUNT(*) FROM experiments WHERE system_type = 'SparseRAG' AND dataset_name = 'FEVER' AND experiment_type = 'noisy'"
    ).fetchone()[0]
    conn.close()
    assert n == 12

    # Other evidence settings than the ones the pools were built with: stop.
    conf.write_text(conf.read_text().replace("EVIDENCE_TOP_K=6", "EVIDENCE_TOP_K=4"), encoding="utf-8")
    stale = _campaign(conf, env)
    assert stale.returncode == 1 and "--rebuild-pools" in stale.stdout

    # The report reads the nested run folders and pools the two replicates.
    from Evaluation.Analysis.effectiveness_report import build_report

    summary = build_report(str(out_root), str(workspace / "report"))["summary.csv"]
    assert set(summary.quarter) == {"q1"} and len(summary) == 14


def test_hybrid_runner_with_stand_in_embeddings(workspace, llm_server):
    """The Hybrid runner end to end (BM25 first stage, embedding re-ranking),
    with stand-in embeddings. Needs the langchain packages of requirements.txt."""
    pytest.importorskip("langchain.retrievers")
    pytest.importorskip("langchain_community.retrievers")

    env = dict(os.environ)
    env.update(
        PYTHONPATH=str(ROOT), LLM_MODEL_PORT=str(PORT), LLM_MODEL_ALIAS="fake-model",
        EMBEDDING_MODEL_NAME="stand-in", EMBEDDING_CACHE_DIR=str(workspace / "emb"),
        EVIDENCE_TOP_K="6", EVIDENCE_EXTRA_TOP_K="2", RETRIEVAL_TOP_N="3",
    )
    cwd = str(ROOT)
    _run("init_db", env, cwd)
    _run("Evaluation.Setup.generate_robustness_datasets", env, cwd)
    _run("Evaluation.Setup.build_evidence_pools", env, cwd)

    from Evaluation.Setup.generate_robustness_datasets import robustness_path

    for dataset, key, n in (("FEVER", "FEVER_DATASET_PATH", 12), ("AVERITEC", "AVERITEC_DATASET_PATH", 20)):
        for condition in ("standard", "noisy", "missing"):
            cell = dict(env, EXPERIMENT_ACTIVE_DATASET=dataset, EXPERIMENT_TYPE=condition,
                        AVERITEC_USE_METADATA="False")
            if condition != "standard":
                cell[key] = str(robustness_path(dataset, condition))
            result = subprocess.run(
                [sys.executable, str(ROOT / "tests" / "run_with_fake_embeddings.py"),
                 "Evaluation.Runners.Controlled.run_baseline_hybrid"],
                cwd=cwd, env=cell, capture_output=True, text=True, timeout=300,
            )
            assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]

            conn = sqlite3.connect(env["SQLDB_PATH"])
            rows, errors, calls = conn.execute(
                """SELECT COUNT(*), SUM(predicted_label = 'Error'), SUM(calls_generation) FROM experiments
                   WHERE system_type = 'HybridRAG' AND dataset_name = ? AND experiment_type = ?""",
                (dataset, condition),
            ).fetchone()
            logs = [r[0] for r in conn.execute(
                """SELECT evidence_log_path FROM experiments
                   WHERE system_type = 'HybridRAG' AND dataset_name = ? AND experiment_type = ?""",
                (dataset, condition),
            )]
            conn.close()
            assert (rows, errors) == (n, 0), (dataset, condition)
            if condition == "missing":
                assert calls == 0
            else:
                assert calls == n
                passed = [len(json.load(open(path))["raw_sources"]) for path in logs]
                assert 1 <= min(passed) and max(passed) <= 3, "at most RETRIEVAL_TOP_N sentences reach the model"
