"""The perturbed datasets and the evidence pools every system receives."""

import json

import pytest

from Evaluation.Utils.evidence import (
    EvidencePools,
    bm25_top,
    build_pool,
    clean_sentences,
    fever_search_pages,
)


def _load(path, jsonl):
    text = open(path, encoding="utf-8").read()
    return [json.loads(l) for l in text.splitlines() if l.strip()] if jsonl else json.loads(text)


@pytest.fixture
def generated(workspace):
    from Evaluation.Setup import generate_robustness_datasets as gen

    gen.generate_all()
    out = {}
    for dataset, jsonl in (("FEVER", True), ("AVERITEC", False)):
        base = workspace / "Datasets" / dataset
        std = "fever_dev_dataset.jsonl" if jsonl else "averitec_dev_dataset.json"
        out[dataset] = {"standard": _load(base / std, jsonl)}
        for condition in gen.CONDITIONS:
            out[dataset][condition] = _load(gen.robustness_path(dataset, condition), jsonl)
    return out


# ------------------------------------------------------------------ pure functions
def test_clean_sentences_dedups_and_caps():
    out = clean_sentences(["  a  b ", "a b", "", "x" * 50], max_chars=10)
    assert out == ["a b", "x" * 10 + " ..."]


def test_bm25_top_is_deterministic_and_relevant():
    sentences = ["the cat sat", "dogs bark loudly", "a cat and a dog", "nothing here"]
    assert bm25_top("cat", sentences, 2) == bm25_top("cat", sentences, 2)
    assert all("cat" in s for s in bm25_top("cat", sentences, 2))
    assert bm25_top("cat", [], 3) == [] and bm25_top("cat", sentences, 0) == []


def test_build_pool_keeps_gold_limits_sizes_and_labels_kinds():
    own = [f"own sentence {i} about rivers" for i in range(50)]
    noise = [f"noise sentence {i} about rivers" for i in range(50)]
    pool = build_pool("rivers", own, gold=["gold fact"], extras=[("noise", noise)], top_k=10, extra_top_k=4)
    kinds = [p["kind"] for p in pool]
    assert kinds.count("gold") == 1 and kinds.count("own") == 9 and kinds.count("noise") == 4
    assert len({p["text"] for p in pool}) == len(pool)
    assert build_pool("q", [], extras=[]) == []


# ------------------------------------------------------------------ generator
@pytest.mark.parametrize("dataset", ["FEVER", "AVERITEC"])
def test_perturbations_keep_identity_and_follow_the_design(generated, dataset):
    data = generated[dataset]
    ids = [str(i) for i in range(len(data["standard"]))]
    nei = "NOT ENOUGH INFO" if dataset == "FEVER" else "Not Enough Evidence"

    for condition in ("missing", "irrelevant", "noisy", "conflicting"):
        rows = data[condition]
        assert [r["internal_id"] for r in rows] == ids, condition
        assert [r["claim"] for r in rows] == [r["claim"] for r in data["standard"]]

    assert all(r["evidence_ids"] == [] and r["label"] == nei for r in data["missing"])

    for r, std in zip(data["irrelevant"], data["standard"]):
        assert r["label"] == nei and r["original_label"] == std["label"]
        assert len(r["evidence_ids"]) == 1 and r["evidence_ids"][0] != r["internal_id"]

    for r, std in zip(data["noisy"], data["standard"]):
        assert r["label"] == std["label"]
        assert len(set(r["noisy_ids"])) == 3 and r["internal_id"] not in r["noisy_ids"]

    for r, std in zip(data["conflicting"], data["standard"]):
        assert r["label"] == std["label"]


def test_fever_donors_have_evidence_and_share_no_page(generated):
    std = {str(i): r for i, r in enumerate(generated["FEVER"]["standard"])}

    def pages(row):
        return {ev[2] for s in row["evidence"] for ev in s if ev[2]}

    for condition, field in (("noisy", "noisy_ids"), ("irrelevant", "evidence_ids"), ("conflicting", "conflict_ids")):
        for r in generated["FEVER"][condition]:
            for donor in r.get(field, []):
                assert pages(std[donor]), "donor must have real evidence"
                assert not (pages(std[donor]) & pages(std[r["internal_id"]]))


def test_generation_is_reproducible(workspace):
    from Evaluation.Setup import generate_robustness_datasets as gen

    gen.generate_all(["FEVER"])
    first = open(gen.robustness_path("FEVER", "noisy")).read()
    gen.generate_all(["FEVER"])
    assert open(gen.robustness_path("FEVER", "noisy")).read() == first


# ------------------------------------------------------------------ pools
@pytest.fixture
def pools(generated, workspace, monkeypatch):
    from Evaluation.Setup import build_evidence_pools as builder

    monkeypatch.setenv("EVIDENCE_TOP_K", "6")
    monkeypatch.setenv("EVIDENCE_EXTRA_TOP_K", "2")
    report = builder.main([])
    return {(r["dataset"], r["condition"], r["metadata"]): r for r in report}


def test_pool_files_exist_for_every_condition(pools):
    for condition in ("standard", "noisy", "irrelevant", "missing", "conflicting"):
        assert ("FEVER", condition, False) in pools
        assert ("AVERITEC", condition, False) in pools and ("AVERITEC", condition, True) in pools


def test_fever_pools(pools, generated):
    std = EvidencePools("FEVER", "standard")
    assert len(std) == 12
    for i, row in enumerate(generated["FEVER"]["standard"]):
        items = std.items(i)
        gold = [x for x in items if x["kind"] == "gold"]
        if row["label"] == "NOT ENOUGH INFO":
            assert not gold and items, "NEI claims get searched pages, never gold"
        else:
            page = row["evidence"][0][0][2]
            assert len(gold) == 1 and gold[0]["text"].startswith(page.replace("_", " ") + ":")
            assert "founded" in gold[0]["text"]
            assert 1 < len(items) <= 6

    noisy = EvidencePools("FEVER", "noisy")
    for i in range(8):
        kinds = [x["kind"] for x in noisy.items(i)]
        assert kinds.count("gold") == 1 and kinds.count("noise") == 6  # 3 claims x 2

    irrelevant = EvidencePools("FEVER", "irrelevant")
    for i, row in enumerate(generated["FEVER"]["standard"]):
        items = irrelevant.items(i)
        assert items and all(x["kind"] == "own" for x in items)
        own_pages = {ev[2].replace("_", " ") for s in row["evidence"] for ev in s if ev[2]}
        assert not any(x["text"].startswith(p + ":") for x in items for p in own_pages)

    missing = EvidencePools("FEVER", "missing")
    assert all(missing.sentences(i) == [] for i in range(12))


def test_averitec_pools(pools, generated):
    claims = generated["AVERITEC"]["standard"]
    std = EvidencePools("AVERITEC", "standard")
    found = 0
    for i, claim in enumerate(claims):
        sentences = std.sentences(i)
        assert 0 < len(sentences) <= 6
        answers = [a["answer"] for q in claim["questions"] for a in q["answers"] if a.get("answer")]
        found += any(" ".join(a.split())[:60] in s for a in answers for s in sentences)
    assert found >= 15, "the gold answers should usually be retrieved into the pool"

    noisy = EvidencePools("AVERITEC", "noisy")
    for i in range(len(claims)):
        kinds = [x["kind"] for x in noisy.items(i)]
        assert kinds.count("noise") == 6 and kinds.count("own") <= 6

    assert all(EvidencePools("AVERITEC", "missing").sentences(i) == [] for i in range(len(claims)))
    assert EvidencePools("AVERITEC", "standard", use_metadata=True).path.endswith("standard_meta.jsonl")


def test_missing_pool_file_gives_a_clear_error(workspace):
    with pytest.raises(FileNotFoundError, match="build_evidence_pools"):
        EvidencePools("FEVER", "standard")


def test_fever_search_handles_missing_index(tmp_path):
    import sqlite3

    conn = sqlite3.connect(tmp_path / "empty.db")
    assert fever_search_pages(conn.cursor(), "Any claim about glass", 2) == []


def test_controlled_runners_all_read_the_shared_pool():
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    runners = list((root / "Evaluation/Runners/Controlled").glob("run_*.py"))
    assert len(runners) == 4
    for runner in runners:
        source = runner.read_text(encoding="utf-8")
        assert "evidence_pools.sentences(data.get(\"internal_id\"))" in source, runner.name
        assert "save_no_evidence_result(" in source, runner.name
        assert "wiki_fts" not in source and "get_evidence_for_claim" not in source, runner.name
