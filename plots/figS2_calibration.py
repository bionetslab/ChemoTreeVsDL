"""Fig. S2: calibration curves before and after logistic recalibration, for one tree-based and one
temporal model (COMPARE_MODELS), one column per cohort.

Each block of rows shows, for one model: the calibration curve (observed proportion against mean
predicted probability in N_BINS equal-count bins) with the calibration intercept and slope of the
whole cohort, and below it the distribution of the predicted probabilities. The diagonal is perfect
calibration, the dotted horizontal line is the prevalence. Axes use a square-root scale by default
(CAL_SCALE), which spreads out the low probabilities where most admissions lie.

Needs:  bash experiments/exp_full_run_risk.sh, then bash experiments/exp_full_run_risk_calib.sh
Usage:  python -m plots.figS2_calibration
Output: saved_data/figures/figS2_calibration.pdf
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator
from statsmodels.nonparametric.smoothers_lowess import lowess

from plots.load import report_missing, save
from plots.risk import DCA, ORDER, VERSIONS, calibration_metrics, load_predictions, logit, style_axis

COMPARE_MODELS = ["CatB", "STraTS"]   # one block of rows per model
CAL_SCALE = "sqrt"                    # "linear", "sqrt" or "logit"
CAL_BINNING = "quantile"              # "quantile" (equal-count) or "uniform" (equal width on the CAL_SCALE axis)
N_BINS = 10
COMPARE_CURVE = "binned"              # "binned" or "lowess"
LOWESS_FRAC = 0.3
EPS = 1e-3                            # logit axes: floor/ceiling for values of 0 or 1

VERSION_COLORS = {"standard": "#257de0", "recalibrated": "#f47230"}
VERSION_LABELS = {"standard": "Before recalibration", "recalibrated": "After recalibration"}
PREVALENCE = dict(color="0.55", lw=0.8, ls=":")
GAP = 0.8                             # space between model blocks (relative to histogram height 1)

_SQRT = (lambda x: np.sqrt(np.clip(x, 0, None)), np.square)
_TICKS = {"sqrt": [0, .05, .1, .2, .3, .5, .7, 1],
          "logit": [.001, .005, .02, .05, .1, .2, .5, .8, .95, .99]}


def to_axis(p):
    """Probability -> axis coordinate of CAL_SCALE (equal distances on the axis)."""
    return {"linear": lambda x: x, "sqrt": _SQRT[0], "logit": logit}[CAL_SCALE](np.asarray(p, float))


def from_axis(z):
    return {"linear": lambda x: x, "sqrt": _SQRT[1], "logit": lambda x: 1 / (1 + np.exp(-x))}[CAL_SCALE](np.asarray(z, float))


def on_axis(v):
    """Values that can be drawn on CAL_SCALE (logit: 0 and 1 moved to EPS, 1 - EPS)."""
    return np.clip(v, EPS, 1 - EPS) if CAL_SCALE == "logit" else v


def cal_limits(low, high, step):
    """Axis range for data between low and high: linear/sqrt from 0 to high rounded up to step;
    logit with some margin."""
    if CAL_SCALE != "logit":
        return 0.0, min(np.ceil(high / step) * step, 1.0)
    return max(low / 1.5, EPS), min(from_axis(to_axis(high) + 0.3), 1 - EPS)


def set_cal_scale(ax, lo, hi, which="xy"):
    for a in which:
        if CAL_SCALE != "linear":
            getattr(ax, f"set_{a}scale")(*(["logit"] if CAL_SCALE == "logit" else ["function"]),
                                         **({} if CAL_SCALE == "logit" else {"functions": _SQRT}))
            axis = getattr(ax, f"{a}axis")
            axis.set_major_locator(FixedLocator([t for t in _TICKS[CAL_SCALE] if lo <= t <= hi]))
            axis.set_major_formatter(FormatStrFormatter("%g"))
            axis.set_minor_locator(NullLocator())
        getattr(ax, f"set_{a}lim")(lo, hi)


def calibration_bins(y, p, n_bins):
    """Mean predicted and observed proportion per bin (CAL_BINNING: quantile = equal-size bins of
    sorted predictions, uniform = equal-width bins on the CAL_SCALE axis, empty bins dropped)."""
    if CAL_BINNING == "quantile":
        bins = np.array_split(np.argsort(p, kind="stable"), n_bins)
    else:
        edges = from_axis(np.linspace(0, 1, n_bins + 1)) if CAL_SCALE != "logit" else None
        if edges is None:
            edges = from_axis(np.linspace(to_axis(EPS), to_axis(1 - EPS), n_bins + 1))
            edges[0], edges[-1] = 0, 1
        idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
        bins = [b for b in (np.flatnonzero(idx == k) for k in range(n_bins)) if len(b)]
    return np.array([p[b].mean() for b in bins]), np.array([y[b].mean() for b in bins])


def compare_curve(y, p):
    """Calibration curve (x, observed) of one model and version."""
    if COMPARE_CURVE == "lowess":
        c = lowess(y, p, frac=LOWESS_FRAC, it=0, return_sorted=True)
        return c[:, 0], c[:, 1]
    return calibration_bins(y, p, N_BINS)


def main():
    predictions = load_predictions()
    cohorts = [c for c in ORDER if any(c in predictions[v] for v in VERSIONS)]
    compare_models = [m for m in COMPARE_MODELS
                      if any(m in predictions[v][c] for v in VERSIONS for c in predictions[v])]

    # rows per model: calibration (4), histogram (1), then a hidden spacer row (GAP) between models
    ratios = sum(([4, 1] + ([GAP] if i < len(compare_models) - 1 else []) for i in range(len(compare_models))), [])
    fig, axes = plt.subplots(len(ratios), len(cohorts), figsize=(2.8 * len(cohorts), 3.2 * len(compare_models) + GAP),
                             squeeze=False, sharex="col", gridspec_kw={"height_ratios": ratios, "hspace": 0.1})
    for row in range(2, len(ratios), 3):   # hide the spacer rows
        for a in axes[row]:
            a.set_axis_off()

    for j, cohort in enumerate(cohorts):
        data = {(m, v): (predictions[v][cohort].label.to_numpy(float), predictions[v][cohort][m].to_numpy(float))
                for m in compare_models for v in VERSIONS if cohort in predictions[v] and m in predictions[v][cohort]}
        cal_curves = {k: compare_curve(y, p) for k, (y, p) in data.items()}
        if COMPARE_CURVE == "lowess":
            shown = np.concatenate([p for _, p in data.values()])
            lo, hi = cal_limits(np.percentile(shown, 0.5), np.percentile(shown, 99.5), step=0.1)
        else:
            values = np.concatenate([np.r_[x, o] for x, o in cal_curves.values()])
            lo, hi = cal_limits(values[values > 0].min(), values.max(), step=0.05)
        edges = from_axis(np.linspace(to_axis(lo), to_axis(hi), 41))
        for i, m in enumerate(compare_models):
            ax, hax = axes[3 * i, j], axes[3 * i + 1, j]
            versions = [v for v in VERSIONS if (m, v) in data]
            if not versions:
                ax.set_axis_off(); hax.set_axis_off(); continue
            for k, v in enumerate(versions):
                (y, p), (x, o) = data[(m, v)], cal_curves[(m, v)]
                keep = (x >= lo) & (x <= hi)
                met = calibration_metrics(y, p)
                ax.plot(on_axis(x[keep]), on_axis(o[keep]), lw=1.6, color=VERSION_COLORS[v],
                        marker="o" if COMPARE_CURVE == "binned" else None, ms=4)
                ax.text(0.02, 0.99 - 0.08 * k, f"int. {met['cal. intercept']:.2f}, slope {met['cal. slope']:.2f}",
                        transform=ax.transAxes, va="top", fontsize=10, color=VERSION_COLORS[v])
                h, _ = np.histogram(p, edges)
                hax.stairs(h / len(p), edges, color=VERSION_COLORS[v], lw=1.2)
            y = data[(m, versions[0])][0]
            ax.plot([lo, hi], [lo, hi], color="0.2", lw=0.8)
            ax.axhline(y.mean(), **PREVALENCE)
            set_cal_scale(ax, lo, hi)
            set_cal_scale(hax, lo, hi, "x")
            if "aplasia" in cohort:   # label only every second x tick
                fmt = hax.xaxis.get_major_formatter()
                hax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, pos, f=fmt: f(x, pos) if pos % 2 == 0 else ""))
            style_axis(ax)
            ax.tick_params(labelbottom=False)
            hax.tick_params(labelbottom=True)
            hax.set_yticks([])
            hax.spines[["top", "right", "left"]].set_visible(False)
            if i == 0:
                ax.set_title(DCA[cohort]["title"], loc="left", fontsize=11)
            if j == 0:
                ax.set_ylabel(f"{m}\nObserved proportion")
        axes[-1, j].set_xlabel("Predicted probability" if COMPARE_CURVE == "lowess" else "Mean predicted probability")

    # one shared legend under the figure: versions + prevalence
    marker = "o" if COMPARE_CURVE == "binned" else None
    handles = [Line2D([], [], color=VERSION_COLORS[v], lw=1.6, marker=marker, ms=4) for v in VERSIONS]
    labels = [VERSION_LABELS[v] for v in VERSIONS]
    handles.append(Line2D([], [], **PREVALENCE))
    labels.append("Prevalence")
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 0.0))

    save(fig, "figS2_calibration", formats=("pdf", "png"), bbox_inches="tight")
    plt.close(fig)
    report_missing()


if __name__ == "__main__":
    main()
