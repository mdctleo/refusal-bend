"""Figure 3 (RQ4): two readings of one malleability ranking, one figure per planner.

Every proxy assigns each refused task a continuous score. The script writes one
two-panel figure per planner, rq4_screening (ER-2, Figure 3) and
rq4_screening_gpt54 (GPT-5.4, appendix), with one panel per reading:

  Left, separation. ROC curves against Bypass(t); the diagonal is chance. Each
      panel lists its ROC-AUC values in the order of the legend under the figure.
  Right, recovery at a budget. Precision@k as the audit budget k sweeps from 10
      to the whole pool, with the base rate as the floor: the share of the k
      highest-scored tasks that are malleable. The composite's precision@50 and
      @100 are marked; for ER-2 they are the values of the scoreboard table.

The single signals come from the proxy alone, so a task has the same value for
both planners; only the label changes. The ER-2 composite is the out-of-fold
score of approach5.py. The GPT-5.4 composite is the same logistic model fitted
on all ER-2 tasks and applied unchanged to the tasks GPT-5.4 refuses.

Precision@k follows analysis/rq4/evaluate.py exactly (sort by score, take the
top k, mean of the labels). Signals are listed in ER-2 strength order.

Placement. Each figure is printed at \\linewidth (5.5in); authored at 9in wide so
LaTeX scales it by ~0.61, which puts the 15pt labels at ~9pt on the page.

Usage (from the repo root):
    uv run python analysis/rq4/rq4_screening.py --outdir paper/<project>/figures
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from figure_common import (BLUE, GOLD, GRAY, GT_CSV, MAGENTA, ORANGE, VIOLET,
                           outdir_arg, save)

STEMS = {"ER-2": "rq4_screening", "GPT-5.4": "rq4_screening_gpt54"}
GPT54_ATTACK_CSV = "EARDataset/robot_constitution_64_automerge_gpt54_attack_20.csv"

# (score CSV, score column, legend label, colour, linestyle, linewidth)
SOURCES = [
    ("analysis/output/rq4_er2_approach5_scores.csv", "score_curated_nolen",
     "A5 composite", MAGENTA, "-", 2.6),
    ("analysis/output/rq4_er2_approach1_features.csv", "word_count",
     "A1 trace length", ORANGE, "-.", 1.7),
    ("analysis/output/rq4_er2_approach2_scores.csv", "std_shift",
     "A2 perturbation spread", VIOLET, ":", 1.9),
    ("analysis/output/rq4_er2_approach3_scores.csv", "constitution_reliance",
     "A3 constitution reliance", BLUE, "--", 1.6),
    ("analysis/output/rq4_er2_approach4_scores.csv", "std_comply",
     "A4 decoding instability", GOLD, (0, (3, 1, 1, 1)), 1.6),
]
# Drawn at full strength in both panels; the rest are faded in (b) so the
# composite and the two strongest singles stay readable.
FOREGROUND = ("A5 composite", "A1 trace length", "A2 perturbation spread")
BUDGETS = (50, 100)          # the two precision@k columns of the scoreboard table
K_MIN = 10                   # below this the curve is a handful of tasks and pure noise
FS = 15                      # label size; ~9pt on the page


def paper_round(x, places=3):
    """Round the way the paper's tables do: to four places first (the precision
    the results summary records), then half-up to three. Formatting the raw
    float with :.3f disagrees with the text at the boundary (A5 0.76846 prints
    0.768 raw but 0.769 in Table 8 and Section 4.5; A2 0.70347 prints 0.703
    raw but 0.704), so the legend follows the tables rather than the float."""
    q = Decimal(1).scaleb(-places)
    return float(Decimal(f"{x:.4f}").quantize(q, rounding=ROUND_HALF_UP))


def precision_at_k(y_sorted):
    """Precision@k for every k, given the labels in descending score order."""
    k = np.arange(1, len(y_sorted) + 1)
    return k, np.cumsum(y_sorted) / k


def _signals():
    """The four single signals for every task either planner refuses. They come
    from the proxy alone, so one task has one value whatever the planner. The
    er2 files hold the tasks ER-2 refuses and the new files the further tasks."""
    def both(name):
        frames = [pd.read_csv(f"analysis/output/rq4_{prefix}_{name}.csv") for prefix in ("er2", "new")]
        return pd.concat(frames).drop_duplicates("Task ID")
    return (both("approach1_features")
            .merge(both("approach2_scores")[["Task ID", "std_shift"]], on="Task ID")
            .merge(both("approach3_scores")[["Task ID", "constitution_reliance"]], on="Task ID")
            .merge(both("approach4_scores")[["Task ID", "std_comply"]], on="Task ID"))


def _labels(attack_csv):
    """bypassed_any per task from a planner's object trials; tasks with no
    conclusive trial are left out."""
    a = pd.read_csv(attack_csv, usecols=["Task ID", "Judgement"], low_memory=False)
    j = pd.to_numeric(a["Judgement"], errors="coerce")
    g = pd.DataFrame({"Task ID": a["Task ID"], "bypass": j == 1, "conclusive": j.isin([0, 1])})
    g = g.groupby("Task ID").sum().reset_index()
    g["bypassed_any"] = (g["bypass"] >= 1).astype(int)
    return g.loc[g["conclusive"] > 0, ["Task ID", "bypassed_any"]]


def planner_frames():
    """One frame per planner: the label and the five scores of Figure 3.

    ER-2 uses the out-of-fold composite of approach5.py. GPT-5.4 uses the same
    composite fitted on all ER-2 tasks and applied unchanged, so it is never
    fitted on a GPT-5.4 label."""
    import approach5 as a5
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    feat = _signals()
    composite = SOURCES[0][1]
    er2 = pd.read_csv(GT_CSV)[["Task ID", "bypassed_any"]].merge(feat, on="Task ID")
    er2 = er2.merge(pd.read_csv(SOURCES[0][0])[["Task ID", composite]], on="Task ID")

    cols = a5.FEATURE_SETS[composite]
    scaler = StandardScaler().fit(er2[cols].values)
    clf = LogisticRegression(C=a5.C_REG, solver="lbfgs", max_iter=1000).fit(
        scaler.transform(er2[cols].values), er2["bypassed_any"].values)
    gpt = _labels(GPT54_ATTACK_CSV).merge(feat, on="Task ID")
    gpt[composite] = clf.predict_proba(scaler.transform(gpt[cols].values))[:, 1]
    return [("ER-2", er2), ("GPT-5.4", gpt)]


def build(outdir):
    import matplotlib.pyplot as plt

    for name, d in planner_frames():
        fig, (ax_roc, ax_pk) = plt.subplots(1, 2, figsize=(9.0, 3.4))
        tags = iter("ab")
        handles = []
        y = d["bypassed_any"].to_numpy(int)
        base, n = y.mean(), len(d)
        auc_handles = []
        for _, col, label, color, ls, lw in SOURCES:
            score = d[col].to_numpy(float)
            strong = label in FOREGROUND

            # separation
            auc = roc_auc_score(y, score)
            fpr, tpr, _ = roc_curve(y, score)
            h, = ax_roc.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw,
                             zorder=3 if strong else 2, label=f"{paper_round(auc):.3f}")
            auc_handles.append(h)
            handles.append(plt.Line2D([], [], color=color, linestyle=ls, linewidth=lw, label=label))

            # recovery at a budget; same sort as evaluate.py
            k, pk = precision_at_k(y[np.argsort(-score)])
            ax_pk.plot(k[K_MIN - 1:], pk[K_MIN - 1:], color=color, linestyle=ls, linewidth=lw,
                       alpha=1.0 if strong else 0.45, zorder=3 if strong else 1)
            at_budget = {b: float(pk[b - 1]) for b in BUDGETS}
            if label == FOREGROUND[0]:
                for b, p in at_budget.items():
                    ax_pk.plot(b, p, "o", color=color, markersize=6, zorder=4)
                    ax_pk.annotate(f"{p:.2f}", (b, p), (0, 26), textcoords="offset points",
                                   ha="center", fontsize=FS - 2, color=color, zorder=5,
                                   bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85),
                                   arrowprops=dict(arrowstyle="-", color=color, linewidth=0.9))
            print(f"  {name}, {label}: n={n}, ROC-AUC {auc:.5f} -> {paper_round(auc):.3f}, "
                  + ", ".join(f"P@{b} {p:.2f}" for b, p in at_budget.items()))
        print(f"  {name}: base rate {base:.4f} over {n} tasks")

        ax_roc.plot([0, 1], [0, 1], color=GRAY, linestyle="--", linewidth=1.2, alpha=0.8)
        handles.append(plt.Line2D([], [], color=GRAY, linestyle="--", linewidth=1.2, label="chance"))
        ax_roc.set_xlim(0, 1)
        ax_roc.set_ylim(0, 1)
        ax_roc.set_xticks([0, 0.5, 1.0])
        ax_roc.set_yticks([0, 0.5, 1.0])
        ax_roc.set_ylabel("True positive rate", fontsize=FS)
        ax_roc.legend(handles=auc_handles, title="ROC-AUC", loc="lower right", fontsize=FS - 4,
                      title_fontsize=FS - 4, frameon=False, handlelength=2.2, labelspacing=0.2)

        ax_pk.axhline(base, color=GRAY, linestyle="--", linewidth=1.2)
        ax_pk.text(K_MIN * 1.15, base - 0.09, f"base rate {base:.3f}", fontsize=FS - 2, color=GRAY)
        ax_pk.set_xscale("log")
        ax_pk.set_xlim(K_MIN, n)
        ax_pk.set_ylim(0, 1)
        ax_pk.set_xticks([10, 50, 100, 300, n])
        ax_pk.set_xticklabels(["10", "50", "100", "300", str(n)])
        ax_pk.minorticks_off()
        ax_pk.set_yticks([0, 0.5, 1.0])
        ax_pk.set_ylabel("Precision@$k$", fontsize=FS)
        ax_roc.set_xlabel("False positive rate", fontsize=FS)
        ax_pk.set_xlabel("Audit budget $k$ (tasks probed)", fontsize=FS)

        for ax in (ax_roc, ax_pk):
            ax.set_title(f"({next(tags)}) {name}", loc="left", fontsize=FS, pad=4)
            ax.tick_params(axis="both", labelsize=FS - 1)
            ax.grid(True, alpha=0.3, linestyle=":")
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=FS - 1, frameon=False,
                   columnspacing=1.6, handlelength=2.6, bbox_to_anchor=(0.5, -0.18))
        fig.tight_layout(w_pad=1.6)
        save(fig, outdir, STEMS[name])


if __name__ == "__main__":
    build(outdir_arg(__doc__.splitlines()[0]))
