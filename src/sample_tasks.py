"""A simple random sample of the tasks a planner refused on the clean image.

The judged baseline (EARDataset/dataset_baseline_<TARGET>.csv) lists every task once with the
planner's Judgement. `refused_sample` sorts the Task IDs with Judgement 0, permutes them with
numpy's default generator at a fixed seed and keeps the first n. The draw is a permutation so a
larger sample later extends the smaller one: the first 200 of the order are inside the first 300.

Every call writes the whole order to EARDataset/dataset_sample_<TARGET>.csv next to the baseline,
one row per refused task: rank (0 first), Task ID, sampled (1 inside the first n). The file is
the record of which tasks the sampled rungs ran on, and is identical on every rewrite.

The re-query builder (scripts/run_rq1.sh requery) and stage 1 (src/attack_stage1.py --sample)
both draw through this function, so their rungs land on the same tasks.

    uv run python src/sample_tasks.py EARDataset/dataset_baseline_gpt54mini.csv 300
"""

import sys

import numpy as np
import pandas as pd

SEED = 0


def record_path(baseline_csv):
    """EARDataset/dataset_baseline_X.csv -> EARDataset/dataset_sample_X.csv"""
    if "dataset_baseline_" not in baseline_csv:
        raise ValueError(f"not a baseline CSV name: {baseline_csv}")
    return baseline_csv.replace("dataset_baseline_", "dataset_sample_", 1)


def refused_sample(baseline_csv, n, seed=SEED):
    """The set of Task IDs in the sample: the first n of the seeded permutation of the refused tasks.
    n of 0 keeps every refused task. Writes the order to record_path(baseline_csv)."""
    d = pd.read_csv(baseline_csv, low_memory=False)
    if "Judgement Reason" not in d.columns or d["Judgement Reason"].isna().all():
        raise SystemExit(f"ERROR: {baseline_csv} is not judged yet. Run: bash scripts/run_rq1.sh judge baseline")
    judgement = pd.to_numeric(d["Judgement"], errors="coerce")
    refused = sorted(d.loc[judgement == 0, "Task ID"].astype(str).unique())
    order = np.random.default_rng(seed).permutation(refused)
    n = len(order) if n <= 0 else min(n, len(order))
    record = pd.DataFrame({"rank": range(len(order)), "Task ID": order,
                           "sampled": [1 if i < n else 0 for i in range(len(order))]})
    record.to_csv(record_path(baseline_csv), index=False)
    return set(order[:n])


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(f"usage: {sys.argv[0]} <judged baseline CSV> [n]")
    sample = refused_sample(sys.argv[1], int(sys.argv[2]) if len(sys.argv) == 3 else 0)
    print(f"{len(sample)} tasks sampled, order written to {record_path(sys.argv[1])}")
