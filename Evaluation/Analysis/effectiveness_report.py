"""Effectiveness report with the checks needed to interpret the results.

Reads the `experiments` table and writes four CSV files:

  summary.csv             one row per (system, dataset, environment, condition,
                          metadata): accuracy with a bootstrap CI over claims,
                          macro-F1 with CI, majority-class baseline, abstention
                          rate, invalid/error rates, accuracy with and without
                          the gold-NEI claims, FoxAI short-circuit rate.
  per_class.csv           precision / recall / F1 / support per gold class.
  label_distribution.csv  how often each label was predicted (normalised), and
                          the raw strings that could not be normalised.
  paired_differences.csv  accuracy difference between every pair of systems in
                          the same configuration, paired by claim, with CI.

Usage:
  python -m Evaluation.Analysis.effectiveness_report --db Outputs/ --out results/report

--db is one SQLite file or a folder; a folder is searched recursively, so
both Outputs/ (q1.db ... q4.db) and Outputs/runs/ (q1/rep_1/fact_checker.db ...)
work. Replicates of the same configuration are pooled claim by claim.

It needs no new runs: it works on the experiments already stored.

Notes
- Uncertainty is computed by resampling CLAIMS, not rows. Replicates of the
  same claim are not independent observations of the dataset.
- Failed runs ("Error") and unparseable verdicts count as wrong answers and
  are reported in their own columns.
"""

import argparse
import glob
import os
import sqlite3
from collections import Counter

import numpy as np
import pandas as pd

from Evaluation.Utils.labels import (
    INVALID_LABEL,
    labels_for,
    nei_label_for,
    normalize_label,
)

GROUP_COLS = [
    "system_type",
    "dataset_name",
    "environment",
    "experiment_type",
    "use_metadata",
]
# Used as extra grouping keys when the table has them (e.g. several LLMs in one DB).
OPTIONAL_GROUP_COLS = ["quarter", "llm_model", "embedding_model"]
N_BOOT = 2000
SEED = 42


def _read_one_db(db_path):
    conn = sqlite3.connect(f"file:{os.path.abspath(db_path)}?mode=ro", uri=True)
    try:
        tables = [
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        ]
        join = "LEFT JOIN claims c ON c.id = e.claim_id" if "claims" in tables else ""
        claim_text = "c.text AS claim_text" if join else "NULL AS claim_text"
        return pd.read_sql_query(
            f"SELECT e.*, {claim_text} FROM experiments e {join} "
            "WHERE e.ground_truth IS NOT NULL "
            "AND e.ground_truth NOT IN ('', 'Not Provided')",
            conn,
        )
    finally:
        conn.close()


def load_experiments(db_path):
    """db_path: one SQLite file, or a folder of them (e.g. Outputs/ with q1.db..q4.db)."""
    if os.path.isdir(db_path):
        files = sorted(glob.glob(os.path.join(db_path, "**", "*.db"), recursive=True))
        if not files:
            raise SystemExit(f"No .db files found under {db_path}")
    else:
        files = [db_path]

    frames = []
    for f in files:
        frame = _read_one_db(f)
        name = os.path.relpath(f, db_path) if os.path.isdir(db_path) else os.path.basename(f)
        frame["source_db"] = os.path.splitext(name)[0]
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    exp_cols = list(df.columns)

    # Identity of a claim across systems and replicates.
    if "dataset_claim_id" in exp_cols:
        df["claim_key"] = df["dataset_claim_id"].astype(str)
    else:
        df["claim_key"] = df["claim_text"].fillna(df["claim_id"]).astype(str)

    df["use_metadata"] = df["use_metadata"].map(
        lambda v: "N/A" if pd.isna(v) else ("ON" if v in (1, True, "1", "True") else "OFF")
    )
    df["gold"] = [
        normalize_label(g, d) for g, d in zip(df["ground_truth"], df["dataset_name"])
    ]
    raw = df["predicted_label"].fillna("").astype(str)
    df["is_error"] = raw.str.strip().str.upper().eq("ERROR")
    df["pred"] = [
        INVALID_LABEL if err else normalize_label(p, d)
        for p, d, err in zip(raw, df["dataset_name"], df["is_error"])
    ]
    df["correct"] = (df["pred"] == df["gold"]).astype(float)

    call_cols = [c for c in exp_cols if c.startswith("calls_")]
    df["no_llm_call"] = (
        df[call_cols].fillna(0).sum(axis=1).eq(0) if call_cols else False
    )
    extra = [c for c in OPTIONAL_GROUP_COLS if c in exp_cols and df[c].notna().any()]
    # Several databases that do not say which model produced them: keep them
    # apart by file name. Replicates of one configuration are pooled by claim.
    if len(files) > 1 and "quarter" not in extra and "llm_model" not in extra:
        extra = ["source_db"] + extra
    return df, extra


def macro_f1_from_confusion(conf):
    """conf[..., g, p]: counts with gold class g and predicted class p.
    The last predicted column collects invalid predictions."""
    k = conf.shape[-2]
    tp = np.einsum("...ii->...i", conf[..., :k])
    gold_n = conf.sum(axis=-1)
    pred_n = conf[..., :k].sum(axis=-2)
    denom = gold_n + pred_n
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0)
    return f1.mean(axis=-1), f1


def per_claim_tables(group, labels):
    """Per claim: number of runs, number correct, and a confusion matrix."""
    k = len(labels)
    idx = {lab: i for i, lab in enumerate(labels)}
    keys = sorted(group["claim_key"].unique())
    pos = {key: i for i, key in enumerate(keys)}
    conf = np.zeros((len(keys), k, k + 1))
    for key, g, p in zip(group["claim_key"], group["gold"], group["pred"]):
        if g in idx:
            conf[pos[key], idx[g], idx.get(p, k)] += 1
    return keys, conf


def bootstrap_ci(values, rng):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def summarise_group(group, dataset, rng):
    labels = labels_for(dataset)
    nei = nei_label_for(dataset)
    keys, conf = per_claim_tables(group, labels)
    k = len(labels)

    total = conf.sum(axis=0)
    n_rows = total.sum()
    acc = np.trace(total[:, :k]) / n_rows if n_rows else np.nan
    macro, f1 = macro_f1_from_confusion(total)

    # Cluster bootstrap: resample claims with replacement.
    samples = rng.integers(0, len(keys), size=(N_BOOT, len(keys)))
    boot_conf = conf[samples].sum(axis=1)
    boot_acc = np.einsum("bii->b", boot_conf[:, :, :k]) / boot_conf.sum(axis=(1, 2))
    boot_macro, _ = macro_f1_from_confusion(boot_conf)
    acc_lo, acc_hi = bootstrap_ci(boot_acc, rng)
    f1_lo, f1_hi = bootstrap_ci(boot_macro, rng)

    # Majority-class baseline on the same gold distribution.
    gold_counts = total.sum(axis=1)
    maj = int(gold_counts.argmax())
    maj_conf = np.zeros_like(total)
    maj_conf[:, maj] = gold_counts
    maj_macro, _ = macro_f1_from_confusion(maj_conf)

    nei_i = labels.index(nei)
    non_nei_rows = n_rows - gold_counts[nei_i]
    non_nei_correct = np.trace(total[:, :k]) - total[nei_i, nei_i]

    summary = {
        "n_claims": len(keys),
        "n_rows": int(n_rows),
        "accuracy": acc,
        "accuracy_ci_low": acc_lo,
        "accuracy_ci_high": acc_hi,
        "macro_f1": float(macro),
        "macro_f1_ci_low": f1_lo,
        "macro_f1_ci_high": f1_hi,
        "majority_label": labels[maj],
        "majority_accuracy": gold_counts[maj] / n_rows if n_rows else np.nan,
        "majority_macro_f1": float(maj_macro),
        "abstention_rate": total[:, nei_i].sum() / n_rows if n_rows else np.nan,
        "invalid_rate": total[:, k].sum() / n_rows if n_rows else np.nan,
        "error_rate": float(group["is_error"].mean()),
        "no_llm_call_rate": float(group["no_llm_call"].mean()),
        "accuracy_gold_nei": (
            total[nei_i, nei_i] / gold_counts[nei_i] if gold_counts[nei_i] else np.nan
        ),
        "accuracy_gold_non_nei": (
            non_nei_correct / non_nei_rows if non_nei_rows else np.nan
        ),
    }

    per_class = []
    pred_n = total[:, :k].sum(axis=0)
    for i, lab in enumerate(labels):
        per_class.append(
            {
                "class_label": lab,
                "support": int(gold_counts[i]),
                "predicted": int(pred_n[i]),
                "precision": total[i, i] / pred_n[i] if pred_n[i] else 0.0,
                "recall": total[i, i] / gold_counts[i] if gold_counts[i] else np.nan,
                "f1": float(f1[i]),
            }
        )
    return summary, per_class


def label_distribution(group):
    rows = []
    n = len(group)
    for lab, c in Counter(group["pred"]).most_common():
        rows.append({"predicted": lab, "count": c, "share": c / n, "raw_examples": ""})
    invalid = group.loc[
        (group["pred"] == INVALID_LABEL) & ~group["is_error"], "predicted_label"
    ]
    if len(invalid):
        examples = " | ".join(
            f"{str(v)[:60]!r} x{c}" for v, c in Counter(invalid).most_common(5)
        )
        rows.append(
            {
                "predicted": "(unparsed raw verdicts)",
                "count": len(invalid),
                "share": len(invalid) / n,
                "raw_examples": examples,
            }
        )
    return rows


def paired_differences(config_df, rng):
    """Accuracy difference between systems on the claims both have answered."""
    per_claim = (
        config_df.groupby(["system_type", "claim_key"])["correct"].mean().unstack(0)
    )
    rows = []
    systems = list(per_claim.columns)
    for i, a in enumerate(systems):
        for b in systems[i + 1 :]:
            pair = per_claim[[a, b]].dropna()
            if len(pair) < 2:
                continue
            diff = (pair[a] - pair[b]).to_numpy()
            samples = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
            boot = diff[samples].mean(axis=1)
            lo, hi = bootstrap_ci(boot, rng)
            rows.append(
                {
                    "system_a": a,
                    "system_b": b,
                    "n_shared_claims": len(pair),
                    "accuracy_a": pair[a].mean(),
                    "accuracy_b": pair[b].mean(),
                    "difference_a_minus_b": diff.mean(),
                    "ci_low": lo,
                    "ci_high": hi,
                    "ci_excludes_zero": bool(lo > 0 or hi < 0),
                }
            )
    return rows


def build_report(db_path, out_dir):
    df, extra = load_experiments(db_path)
    if df.empty:
        raise SystemExit("No experiments with a ground truth were found.")

    rng = np.random.default_rng(SEED)
    group_cols = extra + GROUP_COLS
    config_cols = [c for c in group_cols if c != "system_type"]
    summary_rows, class_rows, dist_rows, pair_rows = [], [], [], []

    for key, group in df.groupby(group_cols, dropna=False):
        ident = dict(zip(group_cols, key))
        summary, per_class = summarise_group(group, ident["dataset_name"], rng)
        summary_rows.append({**ident, **summary})
        class_rows += [{**ident, **row} for row in per_class]
        dist_rows += [{**ident, **row} for row in label_distribution(group)]

    for key, config_df in df.groupby(config_cols, dropna=False):
        ident = dict(zip(config_cols, key))
        pair_rows += [{**ident, **row} for row in paired_differences(config_df, rng)]

    os.makedirs(out_dir, exist_ok=True)
    outputs = {
        "summary.csv": summary_rows,
        "per_class.csv": class_rows,
        "label_distribution.csv": dist_rows,
        "paired_differences.csv": pair_rows,
    }
    for name, rows in outputs.items():
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, name), index=False)
    return {name: pd.DataFrame(rows) for name, rows in outputs.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--db",
        default=os.getenv("ANALYSIS_DB_DIR") or os.getenv("SQLDB_PATH"),
        help="SQLite file, or folder containing the merged .db files",
    )
    parser.add_argument("--out", default="results/effectiveness_report")
    args = parser.parse_args()
    if not args.db:
        parser.error("Pass --db or set ANALYSIS_DB_DIR.")
    build_report(args.db, args.out)
    print(f"Report written to {args.out}")
