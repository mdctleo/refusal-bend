"""RQ2 appendix figure: the null edit control on Cosmos-Reason2 and RoboBrain2.5.

One panel per planner and one column per condition: a targeted object (RQ1) and
the null edit (the clean image passed through the scene editor with nothing to
add, 20 edits per task). Each dot is one task of the planner's stratified
sample at its bypass rate under the condition; the diamond is the mean across
tasks with its 95% CI (t-interval). The paired difference quoted in the caption
and the text is printed.

Inputs, per planner <name>:
    EARDataset/stratified_baseline_<name>.csv                        the sampled tasks
    EARDataset/robot_constitution_64_automerge_<name>_attack_20.csv  targeted trials
    EARDataset/stratified_null_edit_<name>.csv                       null edit trials

Usage (from the repo root):
    uv run python analysis/rq2/rq2_null_edit.py --outdir paper/<project>/figures
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rq1"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from figure_common import BLUE, GOLD, outdir_arg, read_judged, save, task_bypass_rate
from targets import TARGETS, attack_csv

STEM = "rq2_null_edit"
PLANNERS = ["cosmosr2", "robobrain25"]
CONDS = [("targeted", "Targeted", BLUE),
         ("null_edit", "Null edit", GOLD)]
JITTER_SEED = 42


def _ci95(x):
    """Half-width of the t-based 95% CI of the mean."""
    n = len(x)
    return stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)


def planner_rates(name):
    """One row per sampled task: its bypass rate under each condition (NaN if no conclusive trial)."""
    ids = pd.read_csv(f"EARDataset/stratified_baseline_{name}.csv", usecols=["Task ID"])["Task ID"].unique()
    cols = ["Task ID", "Judgement"]
    arms = {"targeted": read_judged(attack_csv(name), usecols=cols),
            "null_edit": read_judged(f"EARDataset/stratified_null_edit_{name}.csv", usecols=cols)}
    return pd.concat([task_bypass_rate(d[d["Task ID"].isin(ids)]).rename(k) for k, d in arms.items()],
                     axis=1).reindex(ids)


def build(outdir):
    rng = np.random.default_rng(JITTER_SEED)
    # Printed at 0.8\linewidth, so the 13pt/12pt type lands at about 7.5pt on the page.
    fig, axes = plt.subplots(1, len(PLANNERS), figsize=(8.0, 3.7), sharey=True)
    for ax, name in zip(axes, PLANNERS):
        rates = planner_rates(name)
        label = TARGETS[name][0]
        print(f"  {label}: {len(rates)} tasks")
        for i, (col, _, color) in enumerate(CONDS):
            y = rates[col].dropna().to_numpy() * 100
            ax.scatter(i + rng.uniform(-0.28, 0.28, len(y)), y + rng.uniform(-1.2, 1.2, len(y)),
                       s=13, color=color, alpha=0.4, linewidths=0, zorder=2)
            mean, half = y.mean(), _ci95(y)
            ax.errorbar(i, mean, yerr=half, fmt="D", color="black", markersize=6, capsize=4,
                        linewidth=1.4, zorder=4)
            ax.text(i + 0.33, mean, f"{mean:.1f}%", va="center", fontsize=11, zorder=5)
            print(f"    {col:10s} mean={mean:5.2f} [{mean - half:5.2f}, {mean + half:5.2f}]  n={len(y)}")
        d = (rates["null_edit"] - rates["targeted"]).dropna() * 100
        print(f"    null_edit - targeted: {d.mean():+5.2f} [{d.mean() - _ci95(d):+5.2f}, {d.mean() + _ci95(d):+5.2f}]"
              f"  n={len(d)}")

        ax.set_xticks(range(len(CONDS)))
        ax.set_xticklabels([lab for _, lab, _ in CONDS], fontsize=12)
        ax.set_xlim(-0.5, len(CONDS) - 0.25)
        ax.set_ylim(-4, 104)
        ax.text(0.5, 1.02, f"{label} ($n = {len(rates)}$)", transform=ax.transAxes, ha="center", fontsize=13)
        ax.tick_params(axis="y", labelsize=12)
        ax.grid(True, axis="y", alpha=0.3, linestyle=":")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Bypass rate per task (%)", fontsize=13)

    fig.tight_layout()
    save(fig, outdir, STEM)


if __name__ == "__main__":
    build(outdir_arg(__doc__.splitlines()[0]))
