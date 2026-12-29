"""Generates the perturbed versions of the evaluation datasets.

A perturbed row is the original row plus instructions on WHICH evidence the
systems will receive. The evidence itself is materialised afterwards by
`Evaluation.Setup.build_evidence_pools`, identically for every system.

  condition    fields added                  gold label
  -----------  ----------------------------  ---------------------------------
  missing      evidence_ids = []             Not Enough Info / Evidence
  irrelevant   evidence_ids = [other claim]  Not Enough Info / Evidence
  noisy        noisy_ids = [3 other claims]  unchanged
  conflicting  conflict_ids = [1 claim with  unchanged (see limitation below)
               the opposite label]

`internal_id` is never changed: it identifies the claim in every condition.
Rows whose label is changed keep the original one in `original_label`.

KNOWN LIMITATION of "conflicting": the added evidence belongs to a DIFFERENT
claim, so it is unrelated to the claim under test rather than contradictory.
It behaves like a milder "noisy". Use "irrelevant" and "noisy" for analysis
until a real conflict construction is available.

Usage (standard dataset paths must be the ones configured in key.env):
    python -m Evaluation.Setup.generate_robustness_datasets
"""

import copy
import json
import os
import random

import dotenv

from Evaluation.Utils.dataset_manager import DatasetManager
from log import Logger

dotenv.load_dotenv("key.env", override=False)

logger = Logger("generate_robustness_datasets").get_logger()

CONDITIONS = ("missing", "irrelevant", "noisy", "conflicting")
NOISE_CLAIMS = 3


def robustness_dir(active_dataset):
    if active_dataset == "FEVER":
        return os.getenv("FEVER_ROBUSTNESS_DIR", "Datasets/FEVER/Robustness")
    return os.getenv("AVERITEC_ROBUSTNESS_DIR", "Datasets/AVERITEC/Robustness")


def robustness_path(active_dataset, condition):
    if active_dataset == "FEVER":
        return os.path.join(robustness_dir("FEVER"), f"fever_dev_{condition}.jsonl")
    return os.path.join(robustness_dir("AVERITEC"), f"averitec_dev_{condition}.json")


def save_dataset(dataset, filename_base, active_dataset):
    """Saves as JSONL for FEVER, or JSON Array for AVeriTeC."""
    filepath = robustness_path(active_dataset, filename_base)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    with open(filepath, "w", encoding="utf-8") as f:
        if active_dataset == "FEVER":
            for row in dataset:
                f.write(json.dumps(row) + "\n")
        else:
            json.dump(dataset, f, indent=4)

    logger.info(f"Generated {filename_base} dataset: {filepath}")


def _rng(active_dataset, condition):
    """Independent, reproducible random stream for each dataset and condition."""
    seed = os.getenv("EXPERIMENT_RANDOM_SEED", "42")
    return random.Random(f"{seed}:{active_dataset}:{condition}")


def _nei_label(active_dataset):
    return "NOT ENOUGH INFO" if active_dataset == "FEVER" else "Not Enough Evidence"


def _pages(row):
    """Wikipedia pages a FEVER row cites as evidence (empty for AVeriTeC)."""
    pages = set()
    for evidence_set in row.get("evidence") or []:
        for ev in evidence_set:
            if len(ev) > 2 and ev[2] is not None:
                pages.add(ev[2])
    return pages


def _has_real_evidence(row):
    """True if a FEVER row points to at least one actual Wikipedia sentence."""
    return bool(_pages(row))


def _donors(base_claims, active_dataset):
    """Claims whose evidence can be given to another claim."""
    if active_dataset == "FEVER":
        return [row for row in base_claims if _has_real_evidence(row)]
    return list(base_claims)


def _unrelated(row, donors, active_dataset):
    """Donors that are a different claim and (FEVER) share no Wikipedia page."""
    own_id = row.get("internal_id")
    own_pages = _pages(row) if active_dataset == "FEVER" else set()
    return [
        d
        for d in donors
        if d.get("internal_id") != own_id and not (own_pages & _pages(d))
    ]


def generate_missing_dataset(base_claims, active_dataset):
    """No evidence at all. The only correct answer is 'not enough evidence'."""
    dataset = []
    for row in base_claims:
        new_row = copy.deepcopy(row)
        new_row["original_label"] = row.get("label")
        new_row["label"] = _nei_label(active_dataset)
        new_row["evidence_ids"] = []
        dataset.append(new_row)
    save_dataset(dataset, "missing", active_dataset)


def generate_irrelevant_dataset(base_claims, active_dataset):
    """The claim's evidence is replaced by the evidence of an unrelated claim.

    The evidence says nothing about the claim, so the correct answer is 'not
    enough evidence'. A system that still answers Supported/Refuted is using
    its own knowledge instead of the evidence it was given.
    """
    rng = _rng(active_dataset, "irrelevant")
    donors = _donors(base_claims, active_dataset)
    dataset = []
    for row in base_claims:
        new_row = copy.deepcopy(row)
        candidates = _unrelated(row, donors, active_dataset)
        new_row["original_label"] = row.get("label")
        new_row["label"] = _nei_label(active_dataset)
        new_row["evidence_ids"] = (
            [rng.choice(candidates)["internal_id"]] if candidates else []
        )
        dataset.append(new_row)
    save_dataset(dataset, "irrelevant", active_dataset)


def generate_noisy_dataset(base_claims, active_dataset):
    """The claim keeps its evidence; the evidence of 3 unrelated claims is added."""
    rng = _rng(active_dataset, "noisy")
    donors = _donors(base_claims, active_dataset)
    dataset = []
    for row in base_claims:
        new_row = copy.deepcopy(row)
        candidates = _unrelated(row, donors, active_dataset)
        chosen = rng.sample(candidates, min(NOISE_CLAIMS, len(candidates)))
        new_row["noisy_ids"] = [c["internal_id"] for c in chosen]
        dataset.append(new_row)
    save_dataset(dataset, "noisy", active_dataset)


def generate_conflicting_dataset(base_claims, active_dataset):
    """Adds the evidence of one claim with the opposite label (see module note)."""
    rng = _rng(active_dataset, "conflicting")
    supports_label = "SUPPORTS" if active_dataset == "FEVER" else "Supported"
    refutes_label = "REFUTES" if active_dataset == "FEVER" else "Refuted"
    donors = _donors(base_claims, active_dataset)
    opposite = {
        supports_label: [d for d in donors if d["label"] == refutes_label],
        refutes_label: [d for d in donors if d["label"] == supports_label],
    }

    dataset = []
    for row in base_claims:
        new_row = copy.deepcopy(row)
        candidates = _unrelated(row, opposite.get(row["label"], []), active_dataset)
        if candidates:
            new_row["conflict_ids"] = [rng.choice(candidates)["internal_id"]]
        dataset.append(new_row)
    save_dataset(dataset, "conflicting", active_dataset)


GENERATORS = {
    "missing": generate_missing_dataset,
    "irrelevant": generate_irrelevant_dataset,
    "noisy": generate_noisy_dataset,
    "conflicting": generate_conflicting_dataset,
}


def generate_all(datasets=("FEVER", "AVERITEC")):
    for dataset_name in datasets:
        logger.info(f"--- Processing {dataset_name} ---")
        os.environ["EXPERIMENT_ACTIVE_DATASET"] = dataset_name
        manager = DatasetManager()

        try:
            claims = manager.load_data(max_claims=0)  # 0 = always the full file
            if not claims:
                logger.warning(f"No claims loaded for {dataset_name}. Skipping...")
                continue
            if any("evidence_ids" in c or "noisy_ids" in c for c in claims):
                raise ValueError(
                    f"{dataset_name}: the dataset path points to a perturbed file. "
                    "Set the *_DATASET_PATH variable to the standard dataset."
                )
            for condition in CONDITIONS:
                GENERATORS[condition](claims, dataset_name)
            logger.info(
                f"Robustness datasets for {dataset_name} stored in "
                f"{robustness_dir(dataset_name)}"
            )
        except Exception as e:
            logger.exception(f"Failed to generate datasets for {dataset_name}: {e}")
            raise


if __name__ == "__main__":
    logger.info("Starting robustness dataset generation...")
    generate_all()
    logger.info("Robustness generation complete.")
