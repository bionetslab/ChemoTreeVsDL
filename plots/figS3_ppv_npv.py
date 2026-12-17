"""Fig. S3: positive and negative predictive value of the recalibrated predictions as a function of
the decision threshold, one column per cohort (PPV in the first row, NPV in the second).

PPV is drawn only where at least MIN_FLAGGED admissions are flagged, NPV only where at least
MIN_FLAGGED are not flagged, so that the curves are not dominated by a handful of admissions at the
ends of the threshold range. The dotted reference line is the prevalence (PPV) and 1 - prevalence (NPV),
i.e. the predictive values of flagging admissions at random.
Models drawn: the best and worst model per family (plots.risk.PLOT_MODELS); set it to None for all.

Needs:  bash experiments/exp_full_run_risk.sh, then bash experiments/exp_full_run_risk_calib.sh
Usage:  python -m plots.figS3_ppv_npv
Output: saved_data/figures/figS3_ppv_npv.pdf
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plots.load import report_missing, save
from plots.risk import (DCA, ORDER, RECAL, confusion_by_threshold, figure_models, load_predictions,
                        model_legend, plot_thresholds, ratio, style_axis)

REF = dict(color="0.5", lw=1.1, ls=":")
METRICS = ["PPV", "NPV"]   # rows; columns in the panel order of ORDER
MIN_FLAGGED = 20           # PPV (NPV) drawn only where at least this many admissions are flagged (not flagged)


def main():
    predictions = load_predictions([RECAL])[RECAL]
    models, colour, ml, dl = figure_models(predictions)

    fig, axes = plt.subplots(len(METRICS), len(ORDER), figsize=(2.5 * len(ORDER), 2.5 * len(METRICS)),
                             sharex="col", squeeze=False)
    for j, cohort in enumerate(ORDER):
        if cohort not in predictions:
            for ax in axes[:, j]:
                ax.set_axis_off()
            continue
        cfg, thr = DCA[cohort], plot_thresholds(cohort)
        preds = predictions[cohort]
        y = preds.label.to_numpy(int)
        conf = {m: confusion_by_threshold(y, preds[m].to_numpy(float), thr) for m in models if m in preds.columns}
        for i, name in enumerate(METRICS):
            ax = axes[i, j]
            for m, (tp, fp, fn, tn) in conf.items():
                val = (np.where(tp + fp >= MIN_FLAGGED, ratio(tp, tp + fp), np.nan) if name == "PPV"
                       else np.where(tn + fn >= MIN_FLAGGED, ratio(tn, tn + fn), np.nan))
                ax.plot(thr, val, color=colour[m], lw=1.8)
            ax.axhline(y.mean() if name == "PPV" else 1 - y.mean(), **REF)
            style_axis(ax)
            if j == 0:
                ax.set_ylabel(name)
        axes[0, j].set_title(cfg["title"], loc="left", fontsize=12)
        axes[0, j].set_xlim(0, cfg["plot_max"])
        axes[-1, j].set_xlabel("Threshold probability")
    fig.tight_layout()
    model_legend(fig, colour, ml, dl,
                 ("Reference", [("Prevalence (PPV)\n1 − prevalence (NPV)", REF)]), fontsize=11)
    save(fig, "figS3_ppv_npv", formats=("pdf", "png"), bbox_inches="tight")
    plt.close(fig)
    report_missing()


if __name__ == "__main__":
    main()
