# Running the evaluation campaign

Instructions for whoever launches the experiments. Follow the steps in order.
Steps 1-3 are done once; step 4 onwards can be repeated.

The pilot answers one question: on the same evidence and with the same budget,
is FoxAI (GraphRAG) better than the simpler systems? Nothing else should be
launched before the pilot results have been read.

## What is compared

| Name in config | Stored as | What it does |
|---|---|---|
| `llm_only` | LLM-Only | No evidence: the model answers from memory. |
| `prompt_stuffing` | PromptStuffing | The whole evidence pool goes in the prompt. |
| `sparse` | SparseRAG | The 5 pool sentences closest to the claim by BM25. |
| `hybrid` | HybridRAG | BM25 picks 20 pool sentences, the embedding model keeps 5. |
| `foxai` | FoxAI-GraphRAG | Summaries and entities of the pool go to a Neo4j graph, then GraphRAG. |

The *evidence pool* of a claim is a fixed list of sentences, built once and read
by all the systems except `llm_only`. The conditions change the pool:

| Condition | Pool | Correct answer |
|---|---|---|
| `standard` | the claim's own evidence | the original label |
| `noisy` | own evidence + sentences from 3 unrelated claims | the original label |
| `irrelevant` | only the evidence of one unrelated claim | "not enough evidence" |
| `missing` | empty | "not enough evidence" (no system calls the model: sanity check only) |
| `conflicting` | own evidence + evidence of a claim with the opposite label | not in the pilot: see Limits |

## 1. Install

```bash
git clone https://github.com/rpietrantuono/FactChecker_v1.git
cd FactChecker_v1
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
python -m pytest tests/ -q        # about 2 minutes, no GPU, no datasets needed
```

All tests must pass. If the Hybrid test is reported as *skipped*, the langchain
packages of `requirements.txt` are not installed in the active environment.

## 2. Data and services

Create `key.env` in the repository folder (template in `README.md`, section
"Configure API Keys & Environment"). The entries the campaign needs:

```env
NEO4J_URI=bolt://<host>:7687
NEO4J_USERNAME=
NEO4J_PASSWORD=
EMBEDDING_CACHE_DIR=models/embeddings
EXPERIMENT_RANDOM_SEED=42
FEVER_DATASET_PATH=Datasets/FEVER/fever_dev_dataset.jsonl
FEVER_ROBUSTNESS_DIR=Datasets/FEVER/Robustness
FEVER_WIKIPEDIA_PAGES_PATH=Datasets/FEVER/wiki-pages/wiki-pages
FEVER_WIKIPEDIA_DB_PATH=Datasets/FEVER/fever_wiki.db
AVERITEC_DATASET_PATH=Datasets/AVERITEC/averitec_dev_dataset.json
AVERITEC_ROBUSTNESS_DIR=Datasets/AVERITEC/Robustness
AVERITEC_KNOWLEDGE_STORE_PATH=Datasets/AVERITEC/dev_knowledge_store
```

The two `*_DATASET_PATH` entries must point to the standard datasets, never to a
file in a `Robustness` folder. Database path, model name, port, condition and
dataset are set by the launcher for each run; values for them in `key.env` are
ignored.

**FEVER.** Use the same 500-claim file used so far
(`Datasets/FEVER/fever_dev_dataset.jsonl`): results are comparable only across
runs on the same file. If it is not available, draw a new balanced sample from
the full labelled development file and keep it:

```bash
python -m Evaluation.Setup.sample_fever_dev --input <full dev file>.jsonl \
    --output Datasets/FEVER/fever_dev_dataset.jsonl --n 500 --seed 42
```

Then build the Wikipedia database and its search index (once; the index is used
to give evidence to the claims labelled NOT ENOUGH INFO, which cite no page):

```bash
python -m Evaluation.Setup.build_fever_db
python -m Evaluation.Setup.setup_bm25_index
```

**AVeriTeC.** `averitec_dev_dataset.json` (500 claims) and the knowledge store
folder with one file per claim named `0.json`, `1.json`, ...

**Neo4j.** One running instance, reachable at `NEO4J_URI`. FoxAI empties and
rebuilds the graph for every claim: do not point two campaigns to the same
instance at the same time, and do not use an instance that holds other data.

**Model server.** Any server with the OpenAI-compatible API
(`/v1/chat/completions`) and a `/health` page. Start it the way it was started
for the previous runs, and note host, port and the model name it expects.

## 3. Configure

Edit `cluster/pilot.conf`: `LLM_MODEL_ALIAS` (the model name the server
expects; it is also stored with every result), `LLAMACPP_HOST`,
`LLM_MODEL_PORT`, `EMBEDDING_MODEL_NAME`. Leave the rest as it is.

If the model server should be started by the launcher, put the command in
`START_LLM_SERVER_CMD`; otherwise leave it empty.

## 4. Prepare and check

```bash
./run_campaign.sh cluster/pilot.conf --prepare-only
```

This checks files and packages, writes the perturbed datasets and builds the
evidence pools. It prints one line per pool, in this form (the numbers here are
made up):

```
FEVER    standard          claims=500  empty=3   cut=0    mean=24.0  {'gold': 610, 'own': 11390}
```

**Send this table back before going on.** What to look at:

- `empty` on `standard`: claims left without evidence. Expected: 0 on AVeriTeC,
  a few at most on FEVER (NOT ENOUGH INFO claims for which the search finds no
  page). A large number means a wrong path or a missing index.
- `mean`: average sentences per claim. On `standard`, expected about 30 on
  AVeriTeC and somewhat fewer on FEVER (a page can have fewer than 30
  sentences); on `noisy`, about 30 more (10 from each of the 3 added claims).
- `cut`: pools longer than what PromptStuffing can put in the prompt (it then
  drops the last, least relevant sentences). If it is more than a few claims on
  any line, stop and report: the comparison assumes it is rare.
- FEVER preparation time. The search for NOT ENOUGH INFO claims runs on the
  whole Wikipedia index and has not been timed on the real data. If it takes
  more than about an hour, stop and report.

## 5. Trial on 20 claims

Set `MAX_CLAIMS=20` in `cluster/pilot.conf` and run:

```bash
./run_campaign.sh cluster/pilot.conf
```

Results go to `Outputs/runs_trial20/`, separate from the real ones. Check that
the last line says `0 failed`. Note how long each system took: it gives the
time for the full pilot (multiply by 25, then by the 2 replicates).
If a cell fails, its log is in `Outputs/runs_trial20/q1/rep_1/logs/`.

Then set `MAX_CLAIMS=0` again.

## 6. Pilot

```bash
./run_campaign.sh cluster/pilot.conf            # directly, e.g. inside tmux
sbatch cluster/campaign.sbatch cluster/pilot.conf   # Slurm: adapt the template first
```

The pilot is 52 runs of 500 claims: 2 replicates x 2 datasets x (5 systems on
`standard`, 4 on `noisy`, 4 on `irrelevant`; `llm_only` reads no evidence, so it
runs on `standard` only).

- It can be stopped and started again with the same command: finished runs are
  skipped, an interrupted run restarts from its first claim.
- `./run_campaign.sh cluster/pilot.conf --dry-run` shows the state of every run
  without running anything.
- Each replicate writes `Outputs/runs/q1/rep_<n>/fact_checker.db`, with logs in
  the `logs/` folder next to it.

While a campaign is running or between its replicates, do not change the code,
the prompts, the datasets or the evidence settings. If the evidence settings or
a dataset file change, the launcher stops and asks for `--rebuild-pools`: in
that case use a new `OUTPUT_ROOT` as well, because old and new results would
not be comparable.

## 7. Report

```bash
python -m Evaluation.Analysis.effectiveness_report --db Outputs/runs --out Outputs/runs/report_pilot
```

It writes four CSV files: `summary.csv` (accuracy and macro-F1 with confidence
intervals, majority baseline, share of abstentions, invalid answers and
errors), `per_class.csv`, `label_distribution.csv`, `paired_differences.csv`
(each system against each other on the same claims).

**Send back:** the `report_pilot` folder, the table printed at step 4, the
output of `git rev-parse HEAD`, `cluster/pilot.conf` as used, and how the model
server was started (command, model file, quantisation). The databases are
needed only if something looks wrong.

## 8. Full campaign (only after the pilot has been read)

One copy of `cluster/full.conf` per model configuration (`QUARTER="q1"`,
`"q2"`, ... with its own LLM and embedding model), run one after the other.
Everything already done in the pilot is skipped. The existing
`Evaluation.Setup.merge_quarters` script reads the same folder layout.

## Limits to keep in mind when reading the results

- `conflicting` does not contain a real contradiction: the added evidence is
  about another claim. It behaves like a milder `noisy` and is left out of the
  pilot until a proper version exists.
- On FEVER, claims labelled NOT ENOUGH INFO get the two pages a text search
  returns for the claim. This is a choice of this evaluation, not part of the
  dataset.
- Baseline verdicts are capped at 200 output tokens (`max_tokens=200`). With a
  model that writes its reasoning before the answer this can cut the verdict.
  Check `invalid_rate` and `error_rate` in `summary.csv`: if they are not close
  to zero for a model, report it before running more.
- Results produced before this version (different prompt, different evidence
  for each system) are not comparable with the new ones.
- Temperature is 0 for every system. The replicates measure what is left of
  the server's run-to-run variation, not sampling variation.
