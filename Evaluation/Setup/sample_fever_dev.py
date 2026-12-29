"""Draws a label-balanced sample of FEVER development claims.

Only needed if you do not already have the sample used so far. The full
development file (shared_task_dev.jsonl) has about 20,000 claims.

    python -m Evaluation.Setup.sample_fever_dev --input shared_task_dev.jsonl \\
        --output Datasets/FEVER/fever_dev_dataset.jsonl --n 500 --seed 42

A different seed, or a different input file, gives a different sample: results
are comparable only across runs that use the same output file.
"""

import argparse
import json
import random
from collections import defaultdict

LABELS = ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")


def sample(rows, n, seed):
    by_label = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)
    rng = random.Random(seed)
    per_label, extra = divmod(n, len(LABELS))
    chosen = []
    for i, label in enumerate(LABELS):
        k = per_label + (1 if i < extra else 0)
        if len(by_label[label]) < k:
            raise ValueError(f"Only {len(by_label[label])} claims with label {label}, need {k}")
        chosen += rng.sample(by_label[label], k)
    rng.shuffle(chosen)
    return chosen


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with open(args.input, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    with open(args.output, "w", encoding="utf-8") as f:
        for row in sample(rows, args.n, args.seed):
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {args.n} claims to {args.output}")
