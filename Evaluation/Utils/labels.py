"""Canonical verdict labels and normalisation of raw LLM verdicts.

The gold labels are the ones used by the datasets themselves. The verdict
prompt asks for "Conflicting Evidence/Cherry-picking", while AVeriTeC spells
the gold label "Conflicting Evidence/Cherrypicking": without normalisation a
faithful answer can never match the gold label.
"""

import re

FEVER_LABELS = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]
AVERITEC_LABELS = [
    "SUPPORTED",
    "REFUTED",
    "NOT ENOUGH EVIDENCE",
    "CONFLICTING EVIDENCE/CHERRYPICKING",
]
INVALID_LABEL = "INVALID"

# Checked in order: the first pattern found in the cleaned text wins.
_PATTERNS = {
    "FEVER": [
        ("NOT ENOUGH INFO", r"NOT ENOUGH|\bNEI\b|INSUFFICIENT"),
        ("REFUTES", r"REFUTE"),
        ("SUPPORTS", r"SUPPORT"),
    ],
    "AVERITEC": [
        ("CONFLICTING EVIDENCE/CHERRYPICKING", r"CONFLICT|CHERRY"),
        ("NOT ENOUGH EVIDENCE", r"NOT ENOUGH|\bNEE\b|INSUFFICIENT"),
        ("REFUTED", r"REFUTE"),
        ("SUPPORTED", r"SUPPORT"),
    ],
}


def labels_for(dataset_name):
    name = str(dataset_name).upper()
    if "AVERITEC" in name:
        return AVERITEC_LABELS
    if "FEVER" in name:
        return FEVER_LABELS
    raise ValueError(f"Unknown dataset: {dataset_name}")


def nei_label_for(dataset_name):
    return labels_for(dataset_name)[2]


def normalize_label(raw, dataset_name):
    """Maps a raw verdict (or a gold label) to its canonical upper-case form.

    Returns INVALID_LABEL when the text matches no label, or matches more than
    one label of different meaning (e.g. the model copied the whole option
    list), so that these cases are counted instead of silently assigned.
    """
    if raw is None:
        return INVALID_LABEL
    text = re.sub(r"[\[\]\*\"'`_]", " ", str(raw).upper())
    text = re.sub(r"\s+", " ", text).strip(" .:;-")
    if not text:
        return INVALID_LABEL

    key = "AVERITEC" if "AVERITEC" in str(dataset_name).upper() else "FEVER"
    matched = [label for label, pattern in _PATTERNS[key] if re.search(pattern, text)]
    if len(matched) == 1:
        return matched[0]
    return INVALID_LABEL
