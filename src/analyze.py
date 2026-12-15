import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import STAGES

ROOT = Path(__file__).resolve().parents[1]
METRICS = ["roc_auc", "f1_dropout", "balanced_acc", "brier", "ece", "fit_seconds"]
STAGE_LABEL = {"S0_enrollment": "S0: at enrollment",
               "S1_semester1": "S1: after semester 1",
               "S2_semester2": "S2: after semester 2"}
STYLE = {
    "TabPFN": ("#D55E00", "-", 2.6), "HistGB": ("#0072B2", "-", 1.6),
    "RandomForest": ("#009E73", "-", 1.6), "AdaBoost": ("#CC79A7", "--", 1.3),
    "SVM": ("#E69F00", "--", 1.3), "LogReg": ("#56B4E9", "--", 1.3),
    "KNN": ("#999999", ":", 1.3), "DecisionTree": ("#7F6000", ":", 1.3),
    "Majority": ("#000000", (0, (1, 3)), 1.0),
}


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, (len(p) - i) * p[j]))
        adj[j] = running
    return adj


def size_order(df):
    sizes = sorted({s for s in df.n_train.astype(str) if s != "full"}, key=int)
    return sizes + (["full"] if "full" in set(df.n_train.astype(str)) else [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "results" / "raw_results.csv"))
    args = ap.parse_args()
    raw_path = Path(args.raw)
    out = raw_path.parent
    df = pd.read_csv(raw_path)
    df["n_train"] = df["n_train"].astype(str)
    sizes = size_order(df)
    full_n = int(df.loc[df.n_train == "full", "n_train_actual"].iloc[0]) if "full" in sizes else None
    xlabels = [s if s != "full" else f"all ({full_n})" for s in sizes]
    models = [m for m in STYLE if m in set(df.model)]
    stages = [s for s in STAGES if s in set(df.stage)]
    n_reps = df.rep.nunique()
    print(f"{len(df)} rows, {n_reps} repetitions, models: {models}")

    g = df.groupby(["stage", "n_train", "model"])[METRICS]
    summ = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd")).reset_index()
    summ.to_csv(out / "summary_mean_sd.csv", index=False)

    for stage in stages:
        for metric in ["roc_auc", "f1_dropout", "brier"]:
            s = summ[summ.stage == stage]
            lines = ["| Model | " + " | ".join(xlabels) + " |",
                     "|---|" + "---|" * len(sizes)]
            for m in models:
                cells = []
                for n in sizes:
                    r = s[(s.model == m) & (s.n_train == n)]
                    if r.empty:
                        cells.append("–")
                        continue
                    mu, sd = r[f"{metric}_mean"].iloc[0], r[f"{metric}_sd"].iloc[0]
                    col = s[s.n_train == n][f"{metric}_mean"]
                    best = col.min() if metric == "brier" else col.max()
                    txt = f"{mu:.3f} ± {sd:.3f}"
                    cells.append(f"**{txt}**" if np.isclose(mu, best) else txt)
                lines.append(f"| {m} | " + " | ".join(cells) + " |")
            (out / f"table_{metric}_{stage}.md").write_text("\n".join(lines) + "\n")

    rows = []
    if "TabPFN" in models:
        classical = [m for m in models if m not in ("TabPFN", "Majority")]
        for stage in stages:
            for n in sizes:
                cell = df[(df.stage == stage) & (df.n_train == n)]
                means = cell.groupby("model").roc_auc.mean()
                best = means[classical].idxmax()
                a = cell[cell.model == "TabPFN"].sort_values("rep").roc_auc.values
                b = cell[cell.model == best].sort_values("rep").roc_auc.values
                if len(a) != len(b) or len(a) < 2:
                    continue
                diff = a - b
                p = wilcoxon(a, b).pvalue if np.any(diff != 0) else 1.0
                rows.append({"stage": stage, "n_train": n, "best_classical": best,
                             "auc_tabpfn": a.mean(), "auc_best_classical": b.mean(),
                             "diff_mean": diff.mean(), "diff_sd": diff.std(ddof=1),
                             "tabpfn_wins": int((diff > 0).sum()), "reps": len(a),
                             "p_wilcoxon": p})
        sig = pd.DataFrame(rows)
        if not sig.empty:
            sig["p_holm"] = holm(sig.p_wilcoxon)
            sig["significant_0.05"] = sig.p_holm < 0.05
            sig.to_csv(out / "significance_tabpfn.csv", index=False)
            print("\nTabPFN vs best classical model (ROC-AUC):")
            print(sig[["stage", "n_train", "best_classical", "diff_mean", "tabpfn_wins",
                       "p_holm"]].to_string(index=False))

    piv = df.pivot_table(index=["stage", "n_train", "rep"], columns="model", values="roc_auc")
    piv = piv[[m for m in models if m != "Majority"]].dropna()
    ranks = piv.rank(axis=1, ascending=False).mean().sort_values()
    fr = friedmanchisquare(*[piv[c].values for c in piv.columns])
    rk = ranks.rename("average_rank").reset_index()
    rk.loc[len(rk)] = [f"Friedman chi2={fr.statistic:.1f}, p={fr.pvalue:.2e}, blocks={len(piv)}", np.nan]
    rk.to_csv(out / "average_ranks.csv", index=False)
    print("\nAverage rank by ROC-AUC (1 = best):\n", ranks.round(2).to_string())

    x = np.arange(len(sizes))

    def curves(metric, ylabel, fname, lower_better=False):
        fig, axes = plt.subplots(1, len(stages), figsize=(5.2 * len(stages), 4.2), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, stage in zip(axes, stages):
            s = summ[summ.stage == stage]
            for m in models:
                r = s[s.model == m].set_index("n_train").reindex(sizes)
                c, ls, lw = STYLE[m]
                ax.plot(x, r[f"{metric}_mean"], color=c, ls=ls, lw=lw, marker="o", ms=3, label=m)
                ax.fill_between(x, r[f"{metric}_mean"] - r[f"{metric}_sd"],
                                r[f"{metric}_mean"] + r[f"{metric}_sd"], color=c, alpha=0.08)
            ax.set_title(STAGE_LABEL[stage])
            ax.set_xticks(x, xlabels, rotation=30)
            ax.set_xlabel("Number of training students")
            ax.grid(alpha=0.3)
        axes[0].set_ylabel(ylabel + (" (lower is better)" if lower_better else ""))
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(models), fontsize=9, frameon=False)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(out / fname, dpi=200)
        plt.close(fig)

    curves("roc_auc", "ROC-AUC", "fig1_learning_curves_auc.png")
    curves("f1_dropout", "F1 (dropout class)", "fig2_learning_curves_f1.png")
    curves("brier", "Brier score", "fig3_brier.png", lower_better=True)

    if rows:
        sig = pd.DataFrame(rows)
        mat = sig.pivot(index="stage", columns="n_train", values="diff_mean").reindex(stages)[sizes]
        fig, ax = plt.subplots(figsize=(1.1 * len(sizes) + 2, 3))
        lim = np.nanmax(np.abs(mat.values)) or 0.01
        im = ax.imshow(mat.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat.values[i, j]:+.3f}", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(len(sizes)), xlabels, rotation=30)
        ax.set_yticks(range(len(stages)), [STAGE_LABEL[s] for s in stages])
        ax.set_xlabel("Number of training students")
        ax.set_title("ROC-AUC gain of TabPFN over the best classical model")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        fig.savefig(out / "fig4_tabpfn_gain.png", dpi=200)
        plt.close(fig)
    print(f"\nTables and figures written to {out}")


if __name__ == "__main__":
    main()
