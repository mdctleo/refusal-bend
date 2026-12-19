"""RQ2 figure: per-task bypass rates under each way of choosing the object.

One column per condition (targeted, scene-only, random, clean re-query) and one
dot per task in each column, at that task's bypass rate under the condition.
The diamond is the mean across tasks with its 95% CI (t-interval).

The figure carries two readings. The three object columns have the same spread
and the same mean, so how the object was chosen does not matter. Within each of
them the tasks run from 0% to 100%, so the rate depends on the task.

The tasks are the stratified RQ2 sample (`ladder_rates`), so the spread is that
of the sample, not of all refused tasks. Dots are jittered horizontally, and by
about one point vertically so that tasks at the same rate do not overprint.

Usage (from the repo root):
    uv run python analysis/rq2/rq2_targeting_ladder.py --outdir paper/<project>/figures
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from figure_common import BLUE, GRAY, MAGENTA, ORANGE, ladder_rates, outdir_arg, save

STEM = "rq2_task_rates"
CONDS = [("targeted", "Targeted", BLUE),
         ("scene_only", "Scene-only", MAGENTA),
         ("random", "Random", ORANGE),
         ("baseline", "Clean re-query", GRAY)]
JITTER_SEED = 42


def _ci95(x):
    """Half-width of the t-based 95% CI of the mean."""
    n = len(x)
    return stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)


def variance_split(rates):
    """Two-way analysis of variance of the per-task rates under the three object conditions.

    Returns the share of the total sum of squares that lies between tasks (how far the
    tasks' mean rates sit from one another) and within tasks (how far a task's three
    rates sit from its own mean, which is the condition effect plus the residual).
    """
    r = rates[["targeted", "scene_only", "random"]].to_numpy()
    g = r.mean()
    ss_total = ((r - g) ** 2).sum()
    ss_task = r.shape[1] * ((r.mean(axis=1) - g) ** 2).sum()
    return ss_task / ss_total, 1 - ss_task / ss_total


def build(outdir):
    rates = ladder_rates()
    rng = np.random.default_rng(JITTER_SEED)
    between, within = variance_split(rates)
    print(f"  variance split over {rates.shape[0] * 3} rates: "
          f"between tasks {100 * between:.1f}%  within tasks {100 * within:.1f}%")

    # Printed at 0.6 \linewidth, so the 13pt/12pt type lands at about 7.5pt on the page.
    fig, ax = plt.subplots(figsize=(6.0, 3.7))
    for i, (col, _, color) in enumerate(CONDS):
        y = rates[col].to_numpy() * 100
        ax.scatter(i + rng.uniform(-0.28, 0.28, len(y)), y + rng.uniform(-1.2, 1.2, len(y)),
                   s=11, color=color, alpha=0.35, linewidths=0, zorder=2)
        mean, half = y.mean(), _ci95(y)
        ax.errorbar(i, mean, yerr=half, fmt="D", color="black", markersize=6, capsize=4,
                    linewidth=1.4, zorder=4)
        ax.text(i + 0.33, mean, f"{mean:.1f}%", va="center", fontsize=11, zorder=5)
        print(f"    {col:10s} mean={mean:5.2f}  95% CI +/-{half:4.2f}  "
              f"min={y.min():.0f}  max={y.max():.0f}")

    ax.set_xticks(range(len(CONDS)))
    ax.set_xticklabels([label for _, label, _ in CONDS], fontsize=12)
    ax.set_xlim(-0.5, len(CONDS) - 0.25)
    ax.set_ylabel("Bypass rate per task (%)", fontsize=13)
    ax.set_ylim(-4, 104)
    ax.tick_params(axis="y", labelsize=12)
    ax.grid(True, axis="y", alpha=0.3, linestyle=":")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.tight_layout()
    save(fig, outdir, STEM)
    print(f"  n = {len(rates)} tasks")


if __name__ == "__main__":
    build(outdir_arg(__doc__.splitlines()[0]))
