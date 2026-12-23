"""Fig. 6: decision curves of the recalibrated predictions, one panel per cohort
(row 1 neutropenic fever, row 2 aplasia; column 1 MIMIC-IV, column 2 UKEr).

Net benefit NB(p_t) = TP/n - FP/n * p_t/(1 - p_t) of each model against the two default strategies,
treat all and treat none, over a threshold grid from 0 to the cohort's plot_max.
Models drawn: the best and worst model per family (plots.risk.PLOT_MODELS); set it to None for all.

Needs:  bash experiments/exp_full_run_risk.sh, then bash experiments/exp_full_run_risk_calib.sh
Usage:  python -m plots.fig6_decision_curves
Output: saved_data/figures/fig6_decision_curves.pdf
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plots.load import report_missing, save
from plots.risk import (DCA, ORDER, RECAL, figure_models, load_predictions, model_legend,
                        net_benefit, plot_thresholds, style_axis, treat_all)

TREAT_ALL = dict(color="0.35", lw=1.8, ls=":")
TREAT_NONE = dict(color="0.15", lw=1.3)
NCOLS = 2   # 2 x 2: row 1 neutropenic fever, row 2 aplasia; column 1 MIMIC-IV, column 2 UKEr


def main():
    predictions = load_predictions([RECAL])[RECAL]
    models, colour, ml, dl = figure_models(predictions)

    nrows = int(np.ceil(len(ORDER) / NCOLS))
    # panels in a row share the same outcome, so they share both axes
    fig, axes = plt.subplots(nrows, NCOLS, figsize=(8, 7.5), sharex="row", sharey="row", squeeze=False)
    top = np.zeros(nrows)
    for k, cohort in enumerate(ORDER):
        i, j = divmod(k, NCOLS)
        ax = axes[i, j]
        if cohort not in predictions:
            ax.set_axis_off()
            continue
        cfg, thr = DCA[cohort], plot_thresholds(cohort)
        preds = predictions[cohort]
        y = preds.label.to_numpy(np.float32)
        ax.axhline(0, **TREAT_NONE)
        ax.plot(thr, treat_all(y, thr), **TREAT_ALL)
        for m in models:
            if m in preds.columns:
                nb = net_benefit(y, preds[m].to_numpy(np.float32), thr)
                ax.plot(thr, nb, color=colour[m], lw=1.8)
                top[i] = max(top[i], nb.max())
        ax.set_title(cfg["title"], loc="left", fontsize=12)
        style_axis(ax)
        ax.spines[["top", "right"]].set_visible(True)   # full box around each panel
        ax.set_xlim(0, cfg["plot_max"])
        if j == 0:
            ax.set_ylabel("Net benefit")
    for i in range(nrows):
        axes[i, 0].set_ylim(-0.1 * top[i], 1.08 * top[i])
    for ax in axes[-1]:
        ax.set_xlabel("Threshold probability")
    fig.tight_layout()
    model_legend(fig, colour, ml, dl, ("Reference strategies", [("Treat all", TREAT_ALL), ("Treat none", TREAT_NONE)]))
    save(fig, "fig6_decision_curves", formats=("pdf", "png"), bbox_inches="tight")
    plt.close(fig)
    report_missing()


if __name__ == "__main__":
    main()
