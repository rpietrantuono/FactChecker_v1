# Evaluation: design and what changed

How to launch the experiments: see `RUNBOOK.md` in the repository root.

## Design

**One evidence pool per claim, the same for every system.** Before any run,
`Evaluation/Setup/build_evidence_pools.py` writes, for each dataset and
condition, the list of sentences of each claim (`Datasets/<DATASET>/Pools/`).
FoxAI, PromptStuffing, SparseRAG and HybridRAG read that file and nothing else.
A system can no longer differ from another in what evidence it is given, only
in what it does with it.

How a pool is built:

| | Own evidence | Added by the condition |
|---|---|---|
| FEVER | the gold sentences, plus the other sentences of the gold pages, ranked by BM25 against the claim, up to `EVIDENCE_TOP_K` (30). Claims labelled NOT ENOUGH INFO cite no page: they get the sentences of the `FEVER_NEI_PAGES` (2) pages a full-text search returns | `EVIDENCE_EXTRA_TOP_K` (10) sentences from each added claim |
| AVeriTeC | the `EVIDENCE_TOP_K` (30) sentences of the claim's knowledge-store file closest to the claim by BM25 | `EVIDENCE_EXTRA_TOP_K` (10) sentences from each added claim's file |

The pool is ordered by BM25 relevance, so that the position of a sentence does
not reveal where it comes from. Each sentence carries a tag (`gold`, `own`,
`noise`, `conflict`) for the analysis; the systems do not see it.

**Same budget.** SparseRAG and HybridRAG pass `RETRIEVAL_TOP_N` (5) sentences to
the model; PromptStuffing passes the whole pool, cut at
`PROMPT_STUFFING_MAX_CHARS` (20,000) by dropping its least relevant sentences;
FoxAI builds its graph from the whole pool. The pool builder prints, as `cut`,
how many pools exceed that limit: if they are more than a few, lower
`EVIDENCE_MAX_SENTENCE_CHARS` or raise the limit before running.

**Same rule without evidence.** If the pool is empty, every system records "not
enough evidence" without calling the model. Before, only FoxAI did.

**Conditions** (`Evaluation/Setup/generate_robustness_datasets.py`):
`standard`, `noisy` (3 unrelated claims added), `irrelevant` (the claim's
evidence replaced by an unrelated claim's; correct answer: not enough
evidence), `missing` (empty pool), `conflicting` (see Limits). `irrelevant` is
new: it tests whether a system abstains when it is given evidence about
something else, which `missing` cannot test because no model is called there.

## Changes

| Change | File |
|---|---|
| Evidence pools and their builder; pools record the settings and dataset file they were built from | `Evaluation/Utils/evidence.py`, `Evaluation/Setup/build_evidence_pools.py` |
| The four controlled runners read the pool; empty pool handled the same way everywhere | `Evaluation/Runners/Controlled/*.py`, `Evaluation/Utils/run_helpers.py` |
| One generator for both datasets; perturbed files keep the claim's `internal_id`; no shared lists between claims; donors of noise never share a page with the claim (FEVER) | `Evaluation/Setup/generate_robustness_datasets.py` |
| Fixed per-claim waits (2-5 s, needed with the hosted API) are now `EXPERIMENT_SLEEP_SECONDS`, default 0 | runners, `Evaluation/Utils/run_helpers.py` |
| `EXPERIMENT_MAX_CLAIMS` to run on the first N claims | `Evaluation/Utils/dataset_manager.py` |
| Both lines of the AVeriTeC prompt now spell the fourth label "Conflicting Evidence/Cherrypicking" | `Utils/prompt_manager.py` |
| The summarizer no longer reloads `key.env` over the values set by the launcher (FoxAI would have written to the database named in `key.env`, and used the model named there) | `Preprocessor/summarizer.py` |
| Every result stores `dataset_claim_id`, `quarter`, `llm_model`, `embedding_model`, `replicate` | `Database/data_entities.py`, `init_db.py` |
| Verdict normalisation (brackets, case, both spellings of "Cherrypicking"); unparseable verdicts counted as INVALID | `Evaluation/Utils/labels.py` |
| Report: confidence intervals by resampling claims, majority baseline, abstention rate, per-class table, label distribution, paired differences; reads nested run folders and pools replicates | `Evaluation/Analysis/effectiveness_report.py` |
| Launcher with a configuration file, one database per replicate, resume, checks before running | `run_campaign.sh`, `cluster/`, `Evaluation/Setup/check_setup.py`, `Evaluation/Setup/campaign_tools.py` |

## Checks

    python -m pytest tests/ -q

The tests use the first 20 claims of the real AVeriTeC development set
(`tests/fixtures/`), a stand-in knowledge store, FEVER-format claims over a
small made-up Wikipedia database, and a stand-in model server. They cover: the
generator, the pools, the labels, the report, the database columns, the
PromptStuffing, SparseRAG, LLM-Only and HybridRAG runners end to end (Hybrid
with stand-in embeddings), and the launcher (run, resume, stale pools).

**Not covered by any test:** the FoxAI runner (it needs Neo4j and the NER and
summarisation calls) and anything on the real datasets. The first real check is
the 20-claim trial of `RUNBOOK.md`, step 5.

## Limits

1. **`conflicting` is not a contradiction.** The added evidence belongs to a
   claim with the opposite label, but is about something else. It behaves like
   a milder `noisy`. A proper version (evidence that contradicts the claim's
   own evidence) is still to be designed.
2. **FEVER evidence for NOT ENOUGH INFO claims is a choice of this evaluation.**
   The dataset gives none; here they get the pages a text search returns. The
   search has not been timed on the full Wikipedia index.
3. **Pool ranking uses BM25 for every system**, including the embedding-based
   ones. A sentence relevant only semantically can be left out of the pool for
   all systems alike. `EVIDENCE_TOP_K` controls how much this matters.
4. **`max_tokens=200` for the baselines' verdict** is unchanged. With a model
   that reasons before answering it can cut the verdict; the report shows it as
   `invalid_rate` / `error_rate`.
5. **Older results are not comparable** with the ones produced by this
   version: the prompt, the temperature and the evidence given to each system
   changed.
6. **Open-web runners are unchanged** and are not part of the default
   campaigns. They can be added to `SYSTEMS` (`openweb_foxai`, ...); they run
   on `standard` only.
