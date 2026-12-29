# Evaluation: what this branch adds and what is still open

## Added in this branch

| Change | File | Needs new runs? |
|---|---|---|
| FEVER noise never includes the claim's own evidence or the empty NEI placeholders | `Evaluation/Setup/generate_robustness_datasets.py` | Yes: regenerate the datasets |
| Verdict normalisation that also handles brackets, case, punctuation and both spellings of "Cherrypicking"; unparseable verdicts are counted as INVALID | `Evaluation/Utils/labels.py` | No |
| Report with CI by resampling claims, majority baseline, abstention rate, per-class table, predicted-label distribution, paired differences between systems | `Evaluation/Analysis/effectiveness_report.py` | No |
| Open-web runners are launched only for "standard" (the perturbations do not reach them) | `run_experiments.sh` | No |

Run the report on the merged databases:

    python -m Evaluation.Analysis.effectiveness_report --db Outputs/ --out results/report

Run the checks (synthetic data, no LLM or Neo4j needed):

    python -m pytest tests/ -q

## Still open

1. **AVeriTeC "conflicting" is currently identical to "standard".** The
   generator now writes `conflict_ids`, but no runner reads that field.
2. **"Conflicting" evidence is unrelated, not contradictory.** On both
   datasets it is the evidence of a different claim.
3. **Systems do not receive the same evidence.** FEVER: FoxAI and
   PromptStuffing get the gold sentences, Sparse and Hybrid search the whole
   Wikipedia index. AVeriTeC: top-30 BM25 sentences (FoxAI), top-2 (Sparse),
   first 20,000 characters (PromptStuffing).
4. **NEI short-circuit exists only in FoxAI.** The report shows it as
   `no_llm_call_rate` and gives accuracy separately for gold-NEI claims.
5. **Schema.** The analysis scripts use `quarter`, `llm_model`,
   `embedding_model`, `replicate` and `dataset_claim_id`, which the runners in
   this repository do not write.
6. **Prompt and temperature changed on 28 Dec.** Results produced before that
   date used a different verdict prompt and summariser temperature, so they
   are not comparable with new runs.
