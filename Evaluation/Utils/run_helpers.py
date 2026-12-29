"""Small helpers shared by the experiment runners."""

import os
import time

from Database.data_entities import Answer, Experiment


def nei_label_for(dataset):
    return "NOT ENOUGH INFO" if str(dataset).upper() == "FEVER" else "Not Enough Evidence"


def retrieval_top_n():
    """Sentences a retrieval baseline passes to the LLM."""
    return int(os.getenv("RETRIEVAL_TOP_N", "5"))


def pause(default_seconds=0.0):
    """Optional wait between claims (EXPERIMENT_SLEEP_SECONDS).

    The original runners slept to respect a hosted API's rate limit. A local
    model server needs no wait, so the default is 0 for dataset experiments.
    """
    raw = os.getenv("EXPERIMENT_SLEEP_SECONDS", "").strip()
    try:
        seconds = float(raw) if raw else float(default_seconds)
    except ValueError:
        seconds = float(default_seconds)
    if seconds > 0:
        time.sleep(seconds)


def save_no_evidence_result(
    system_type, metadata, data, claim_id, claim_text, ground_truth, use_meta
):
    """Records the answer every controlled system gives to an EMPTY evidence pool.

    With no evidence at all the only admissible verdict is "not enough
    evidence". Applying the same rule in every runner, without calling the
    LLM, keeps the systems comparable. These rows have zero LLM calls, so the
    analysis can report them separately.
    """
    label = nei_label_for(metadata["dataset_name"])
    query_result = f"VERDICT: {label}\nREASONING: No evidence provided by the dataset."

    Answer(claim_id=claim_id, answer=query_result, graphs_folder=None)
    Experiment(
        claim_id=claim_id,
        dataset_claim_id=data.get("internal_id"),
        predicted_label=label,
        ground_truth=ground_truth,
        latencies={"preprocessor": 0.0, "retrieval": 0.0, "generation": 0.0},
        tokens={"preprocessor": 0, "retrieval": 0, "generation": 0},
        calls={"preprocessor": 0, "retrieval": 0, "generation": 0},
        evidence_data={
            "claim_text": claim_text,
            "raw_sources": [],
            "query_result": query_result,
        },
        system_type=system_type,
        environment=metadata["environment"],
        dataset_name=metadata["dataset_name"],
        experiment_type=metadata["experiment_type"],
        use_metadata=use_meta,
    )
    return label
