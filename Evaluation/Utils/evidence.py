"""One place where the controlled runners read AVeriTeC evidence.

Every runner must see the same sentences for the same claim and condition.
The robustness datasets steer this through three optional fields:

  evidence_ids  knowledge stores that replace the claim's own one
                ([] = no evidence at all). Default: the claim's internal_id.
  noisy_ids     stores of unrelated claims, added on top.
  conflict_ids  store of a claim with the opposite label, added on top.
"""


def averitec_store_ids(data):
    """Ordered ids of the knowledge stores to load for one dataset row."""
    if "evidence_ids" in data:
        ids = list(data.get("evidence_ids") or [])
    else:
        ids = [data.get("internal_id")]
    ids += list(data.get("noisy_ids") or [])
    ids += list(data.get("conflict_ids") or [])
    return [i for i in ids if i is not None]


def collect_averitec_sentences(retriever, data):
    """All sentences a controlled system may use for this row."""
    sentences = []
    for store_id in averitec_store_ids(data):
        found = retriever.get_evidence_for_claim(store_id)
        if found:
            sentences.extend(found)
    return sentences
