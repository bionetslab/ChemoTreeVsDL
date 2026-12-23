"""Predictions and shared helpers for the clinical-utility figures (Fig. 6, Fig. S2, Fig. S3).

Two versions of the out-of-fold test predictions are built per cohort:
    standard      test predictions of the nested-CV refit on train+val (the runs of Table 1)
    recalibrated  train-only refit of the same configuration, with a logistic recalibration
                  logit(p') = a + b * logit(p) fitted on the val split of the same outer fold and
                  applied to its test predictions

Prediction files below saved_data/<dataset>/results/<cohort>/ (prefix = full_run_risk):
    ML  test        non_time_series/<model>/<prefix>/fold_<k>/test_predictions.pkl
        calib_val   non_time_series/<model>/<prefix>_calib/fold_<k>/val_predictions.pkl
        calib_test  non_time_series/<model>/<prefix>_calib/fold_<k>/test_predictions.pkl
    TS  test        time_series/standard/<model>/<prefix>/fold_<k>/grid_nested/output_dict.pkl
        calib_val   time_series/standard/<model>/<prefix>/fold_<k>/grid_calib/output_dict_val.pkl
        calib_test  time_series/standard/<model>/<prefix>/fold_<k>/grid_calib/output_dict.pkl

Needs:  bash experiments/exp_full_run_risk.sh, then bash experiments/exp_full_run_risk_calib.sh
Not a figure script; imported by fig6_decision_curves.py, figS2_calibration.py, figS3_ppv_npv.py.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.lines import Line2D
from sklearn.metrics import brier_score_loss

from config.constants import SAVED_DATA_DIR
from plots.load import note_missing

PREFIX = "full_run_risk"
FOLDS = range(5)
VERSIONS = ["standard", "recalibrated"]
RECAL = "recalibrated"          # version shown in the decision-curve and PPV/NPV figures

# model directory -> name in the paper
ML_MODELS = {"logistic_regression": "LR", "random_forest": "RF", "gradient_boosting": "GB",
             "xgboost": "XGB", "catboost": "CatB"}
TS_MODELS = {"mlp": "MLP", "gru": "GRU", "lstm": "LSTM", "tcn": "TCN", "sand": "SAnD",
             "grud": "GRU-D", "interpnet": "InterpNet", "strats": "STraTS"}
MODEL_ORDER = [*ML_MODELS.values(), *TS_MODELS.values()]

# cohorts in the order of the figure panels (row 1 neutropenic fever, row 2 aplasia), with their dataset
ORDER = {"mimic_cohort_NF_30_days": "MIMIC_IV", "uker_cohort_NF_30_days": "UKEr",
         "mimic_cohort_aplasia_45_days": "MIMIC_IV", "uker_cohort_aplasia_45_days": "UKEr"}

# models drawn in the figures (None = all): best and worst model per family by mean AUC-ROC
# over the four cohorts of Table 1
PLOT_MODELS = ["CatB", "LR", "STraTS", "InterpNet"]

# one threshold configuration per cohort, used by every figure:
#   range    = thresholds of clinical interest (decision-curve summary)
#   points   = prespecified decision thresholds
#   plot_max = right end of the x-axis of the decision-curve and PPV/NPV figures (which start at 0)
#   step     = spacing of the threshold grid
DCA = {"mimic_cohort_NF_30_days":      dict(title="Neutropenic fever (MIMIC-IV)", range=(0.05, 0.20), points=(0.10, 0.20), plot_max=0.25, step=0.005),
       "uker_cohort_NF_30_days":       dict(title="Neutropenic fever (UKEr)",     range=(0.05, 0.20), points=(0.10, 0.20), plot_max=0.25, step=0.005),
       "mimic_cohort_aplasia_45_days": dict(title="Aplasia (MIMIC-IV)",           range=(0.10, 0.40), points=(0.20, 0.30), plot_max=0.50, step=0.01),
       "uker_cohort_aplasia_45_days":  dict(title="Aplasia (UKEr)",               range=(0.10, 0.40), points=(0.20, 0.30), plot_max=0.50, step=0.01)}


# ---------------------------------------------------------------- predictions
def pred_file(dataset, cohort, model, fold, split):
    res = SAVED_DATA_DIR / dataset / "results" / cohort
    if model in ML_MODELS:
        d = res / "non_time_series" / model
        return {"test": d / PREFIX / f"fold_{fold}" / "test_predictions.pkl",
                "calib_val": d / f"{PREFIX}_calib" / f"fold_{fold}" / "val_predictions.pkl",
                "calib_test": d / f"{PREFIX}_calib" / f"fold_{fold}" / "test_predictions.pkl"}[split]
    d = res / "time_series" / "standard" / model / PREFIX / f"fold_{fold}"
    return {"test": d / "grid_nested" / "output_dict.pkl",
            "calib_val": d / "grid_calib" / "output_dict_val.pkl",
            "calib_test": d / "grid_calib" / "output_dict.pkl"}[split]


def get_preds(dataset, cohort, model, fold, split):
    """Predictions of one run (hadm_id, Labels, Prob), None if the file is missing."""
    path = pred_file(dataset, cohort, model, fold, split)
    if not path.exists():
        note_missing(path)
        return None
    return pd.read_pickle(path)[["hadm_id", "Labels", "Prob"]]


def subject_ids(dataset, cohort):
    """hadm_id -> subject_id, for the patient-clustered bootstrap."""
    f = SAVED_DATA_DIR / dataset / "cohorts" / f"{cohort}.csv.gz"
    if not f.exists():
        note_missing(f)
        return None
    return pd.read_csv(f, usecols=["hadm_id", "subject_id"]).set_index("hadm_id").subject_id


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_recalibration(y, p):
    """Logistic recalibration: intercept a and slope b on logit(p)."""
    return sm.GLM(y, sm.add_constant(logit(p)), family=sm.families.Binomial()).fit().params


def apply_recalibration(params, p):
    return 1 / (1 + np.exp(-(params[0] + params[1] * logit(p))))


def collect_standard(dataset, cohort):
    """Merge the test predictions of all models and folds: hadm_id, subject_id, fold, label, <models>."""
    h2s = subject_ids(dataset, cohort)
    if h2s is None:
        return None
    per_fold, missing = [], []
    for fold in FOLDS:
        df = None
        for model, name in {**ML_MODELS, **TS_MODELS}.items():
            p = get_preds(dataset, cohort, model, fold, "test")
            if p is None:
                missing.append(f"{name} fold {fold}")
                continue
            f = f"{cohort} {name} fold {fold}"
            p = p.rename(columns={"Labels": "label", "Prob": name})
            assert p.hadm_id.is_unique, f
            if df is None:
                df = p
            else:  # all models must predict the same admissions with the same labels
                assert set(p.hadm_id) == set(df.hadm_id), f"{f}: different test admissions"
                df = df.merge(p, on="hadm_id", suffixes=("", "_new"))
                assert (df.label == df.label_new).all(), f"{f}: labels differ"
                df = df.drop(columns="label_new")
        if df is not None:
            per_fold.append(df.assign(fold=fold))
    if not per_fold:
        return None
    if missing:
        print(f"  {cohort}: missing test predictions for {missing}")
    preds = pd.concat(per_fold, ignore_index=True)
    assert preds.hadm_id.is_unique, "an admission is in more than one test fold"
    preds["subject_id"] = h2s.reindex(preds.hadm_id).values
    assert preds.subject_id.notna().all(), f"{cohort}: admissions not in the cohort file"
    models = [c for c in MODEL_ORDER if c in preds]
    return preds[["hadm_id", "subject_id", "fold", "label", *models]].astype({"subject_id": int, "label": int})


def collect_recalibrated(dataset, cohort, standard):
    """Train-only refit, recalibrated per fold on its val split, in the format of the standard table,
    for the models with all five refits."""
    recal, incomplete = {}, []
    for model, name in {**ML_MODELS, **TS_MODELS}.items():
        runs = [(get_preds(dataset, cohort, model, f, "calib_val"),
                 get_preds(dataset, cohort, model, f, "calib_test")) for f in FOLDS]
        if any(val is None or test is None for val, test in runs):
            incomplete.append(name)
            continue
        parts = []
        for fold, (val, test) in enumerate(runs):
            params = fit_recalibration(val.Labels.to_numpy(float), val.Prob.to_numpy(float))
            parts.append(pd.DataFrame({"hadm_id": test.hadm_id.values, "fold": fold, "label_check": test.Labels.values,
                                       name: apply_recalibration(params, test.Prob.to_numpy(float))}))
        recal[name] = pd.concat(parts)
    if incomplete:
        print(f"  {cohort}: no complete train-only refits for {incomplete}")
    if not recal:
        return None
    out = standard[["hadm_id", "subject_id", "fold", "label"]]
    for name, df in recal.items():
        out = out.merge(df, on=["hadm_id", "fold"], how="left", validate="1:1")
        assert out[name].notna().all(), f"{name}: test admissions differ from the standard run"
        assert (out.label == out.label_check).all(), f"{name}: labels differ"
        out = out.drop(columns="label_check")
    return out[["hadm_id", "subject_id", "fold", "label", *[m for m in MODEL_ORDER if m in recal]]]


def load_predictions(versions=VERSIONS):
    """{version: {cohort: table}} for the cohorts with predictions, in the panel order of ORDER."""
    predictions = {v: {} for v in versions}
    for cohort, dataset in ORDER.items():
        standard = collect_standard(dataset, cohort)
        if standard is None:
            print(f"{cohort}: no test predictions, skipped")
            continue
        if "standard" in predictions:
            predictions["standard"][cohort] = standard
        if RECAL in predictions:
            recalibrated = collect_recalibrated(dataset, cohort, standard)
            if recalibrated is not None:
                predictions[RECAL][cohort] = recalibrated
        for v in versions:
            if cohort in predictions[v]:
                p = predictions[v][cohort]
                print(f"{cohort} [{v}]: {len(p)} admissions, {p.subject_id.nunique()} patients, "
                      f"prevalence {p.label.mean():.3f}, models: {list(p.columns[4:])}")
    if not any(predictions[v] for v in versions):
        raise SystemExit("No risk predictions found. Run experiments/exp_full_run_risk.sh and "
                         "experiments/exp_full_run_risk_calib.sh first.")
    return predictions


# ---------------------------------------------------------------- metrics
def thresholds(cohort):
    """Threshold grid over the range of clinical interest."""
    (lo, hi), step = DCA[cohort]["range"], DCA[cohort]["step"]
    t = np.round(np.arange(lo, hi + step / 2, step), 4)
    assert all(np.isclose(t, pt).any() for pt in DCA[cohort]["points"]), f"{cohort}: prespecified threshold not on the grid"
    return t


def plot_thresholds(cohort):
    """Threshold grid from 0 to plot_max (figures)."""
    step = DCA[cohort]["step"]
    return np.round(np.arange(0, DCA[cohort]["plot_max"] + step / 2, step), 4)


def net_benefit(y, p, thr, w=None):
    """Net benefit per threshold; w = (B, n) bootstrap weights (rows) or None. Returns (B, T) or (T,)."""
    I = (p[:, None] >= thr[None, :]).astype(np.float32)        # n x T: treated at threshold
    odds = thr / (1 - thr)
    if w is None:
        n = len(y)
        return (y @ I) / n - ((1 - y) @ I) / n * odds
    n = w.sum(1, keepdims=True)
    return (w @ (y[:, None] * I)) / n - (w @ ((1 - y)[:, None] * I)) / n * odds


def treat_all(y, thr, w=None):
    prev = y.mean() if w is None else ((w @ y) / w.sum(1))[:, None]
    return prev - (1 - prev) * thr / (1 - thr)


def cluster_bootstrap_weights(groups, n_boot, seed):
    """(n_boot, n) weights: each admission counts as often as its patient was drawn."""
    codes, uniq = pd.factorize(groups)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=n_boot)
    return counts[:, codes].astype(np.float32)


def confusion_by_threshold(y, p, thr):
    I = p[:, None] >= thr[None, :]
    tp = (I & (y[:, None] == 1)).sum(0)
    fp = (I & (y[:, None] == 0)).sum(0)
    return tp, fp, (y == 1).sum() - tp, (y == 0).sum() - fp


def ratio(a, b):
    """a / b, NaN where b == 0 (e.g. PPV when nobody is flagged)."""
    return np.divide(a, b, out=np.full(np.shape(a), np.nan, dtype=float), where=np.asarray(b) > 0)


def calibration_metrics(y, p):
    lp = logit(p)
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    intercept = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    brier = brier_score_loss(y, p)
    return {"Brier": brier, "scaled Brier": 1 - brier / (y.mean() * (1 - y.mean())),
            "cal. intercept": intercept, "cal. slope": slope, "E/O": p.mean() / y.mean()}


# ---------------------------------------------------------------- shared figure style
# two close oranges for classical ML, two close blues for deep learning; all solid
ML_COLOURS = ["#f2a05c", "#c0441a"]
DL_COLOURS = ["#78ade3", "#1f5aa6"]


def figure_models(predictions):
    """(models, colour per model, classical models, deep-learning models) for the figures."""
    available = {m for c in predictions for m in predictions[c].columns[4:]}
    models = [m for m in MODEL_ORDER if m in available and (PLOT_MODELS is None or m in PLOT_MODELS)]
    ml = [m for m in models if m in ML_MODELS.values()]
    dl = [m for m in models if m in TS_MODELS.values()]
    if len(ml) > 2 or len(dl) > 2:
        raise ValueError(f"Colour scheme expects at most 2 models per family; got ML={ml}, DL={dl}. Set PLOT_MODELS.")
    return models, {**dict(zip(ml, ML_COLOURS)), **dict(zip(dl, DL_COLOURS))}, ml, dl


def style_axis(ax):
    ax.grid(color="0.92", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def model_legend(fig, colour, ml, dl, reference, fontsize=9):
    """Legend under the figure: three side-by-side columns (classical ML, deep learning, reference lines).
    reference: (title, [(label, line style dict), ...])."""
    groups = [("Classical models", [(m, Line2D([], [], color=colour[m], lw=1.8)) for m in ml]),
              ("Deep learning models", [(m, Line2D([], [], color=colour[m], lw=1.8)) for m in dl]),
              (reference[0], [(label, Line2D([], [], **style)) for label, style in reference[1]])]
    for x, (title, items) in zip([1 / 6, 1 / 2, 5 / 6], groups):
        if not items:
            continue
        labels, handles = zip(*items)
        fig.legend(handles, labels, loc="upper center", ncol=1, frameon=False, fontsize=fontsize,
                   title=title, title_fontsize=fontsize, alignment="left", bbox_to_anchor=(x, 0.01))
