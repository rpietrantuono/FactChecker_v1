# Evaluation: what this branch adds and what is still open

## Added in this branch

| Change | File | Needs new runs? |
|---|---|---|
| All controlled runners load AVeriTeC evidence through one function that reads `evidence_ids`, `noisy_ids` and `conflict_ids` (before, `conflict_ids` was ignored) | `Evaluation/Utils/evidence.py` | Yes |
| The "missing" set keeps the claim's `internal_id` (it used to overwrite it) | `Evaluation/Setup/generate_robustness_datasets.py` | Yes: regenerate the datasets |
| FEVER noise never includes the claim's own evidence or the empty NEI placeholders | `Evaluation/Setup/generate_robustness_datasets.py` | Yes: regenerate the datasets |
| Every result stores `dataset_claim_id`, `quarter`, `llm_model`, `embedding_model`, `replicate`; older databases get the columns on first write | `Database/data_entities.py`, `init_db.py` | No |
| Verdict normalisation that also handles brackets, case, punctuation and both spellings of "Cherrypicking"; unparseable verdicts are counted as INVALID | `Evaluation/Utils/labels.py` | No |
| Report with CI by resampling claims, majority baseline, abstention rate, per-class table, predicted-label distribution, paired differences between systems | `Evaluation/Analysis/effectiveness_report.py` | No |
| Open-web runners are launched only for "standard" (the perturbations do not reach them) | `run_experiments.sh` | No |

Before launching, set `EXPERIMENT_QUARTER` and `EXPERIMENT_REPLICATE` (see
`run_experiments.sh`). Model names are read from `LLM_MODEL_NAME` (or
`LLM_MODEL_ALIAS`) and `EMBEDDING_MODEL_NAME`.

Run the report on the merged databases:

    python -m Evaluation.Analysis.effectiveness_report --db Outputs/ --out results/report

Run the checks (synthetic data, no LLM or Neo4j needed):

    python -m pytest tests/ -q

## Still open

1. **"Conflicting" evidence is unrelated, not contradictory.** On both
   datasets it is the evidence of a different claim with the opposite label,
   added to the claim's own evidence. It behaves like a milder "noisy".
2. **Systems do not receive the same evidence.** FEVER: FoxAI and
   PromptStuffing get the gold sentences, Sparse and Hybrid search the whole
   Wikipedia index. AVeriTeC: all runners now load the same sentences, but
   use different budgets: top-30 BM25 sentences (FoxAI), top-2 (Sparse),
   first 20,000 characters in file order (PromptStuffing).
3. **PromptStuffing probably does not see the AVeriTeC perturbations.** Added
   stores are appended after the claim's own store; if that store alone fills
   the 20,000 characters, the added text is cut off.
4. **NEI short-circuit exists only in FoxAI.** The report shows it as
   `no_llm_call_rate` and gives accuracy separately for gold-NEI claims.
5. **Prompt and temperature changed on 28 Dec.** Results produced before that
   date used a different verdict prompt and summariser temperature, so they
   are not comparable with new runs.
