"""
Performance stratified by the time from the LAST chemotherapy procedure to discharge (MIMIC-IV).
Might require to rerun the models if prior run did not save the hadm_id in the predictions.

    python -m training.ml.ml_main --action train --dataset MIMIC_IV --cohort <cohort> \
        --model_type catboost --feature_selection 1 --oversampling minority \
        --grid_search 0 --load_data 0 --prefix full_run_ids

Usage:
    MIMIC_DIR=/path/to/mimiciv/3.1/ python -m experiments.chemo_timing
    MIMIC_DIR=... python -m experiments.chemo_timing --models catboost strats --bins 5
    MIMIC_DIR=... python -m experiments.chemo_timing --prefix full_run_ids --metric AUC-PRC
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config.constants import MIMIC_DIR, SAVED_DATA_DIR, SUPPORTING_FILES_DIR

COHORTS = {"mimic_cohort_NF_30_days": "Neutropenic fever",
           "mimic_cohort_aplasia_45_days": "Aplasia"}
ML_MODELS = {"logistic_regression": "LR", "random_forest": "RF", "gradient_boosting": "GB",
             "xgboost": "XGB", "catboost": "CatB"}
TS_MODELS = {"mlp": "MLP", "gru": "GRU", "lstm": "LSTM", "tcn": "TCN", "sand": "SAnD",
             "grud": "GRU-D", "interpnet": "InterpNet", "strats": "STraTS"}
MODELS = {**ML_MODELS, **TS_MODELS}
N_FOLDS = 5


# --------------------------------------------------------------------------- predictions

def pred_file(cohort, model, prefix, fold):
    res = SAVED_DATA_DIR / "MIMIC_IV" / "results" / cohort
    if model in ML_MODELS:
        return res / "non_time_series" / model / prefix / f"fold_{fold}" / "test_predictions.pkl"
    return res / "time_series" / "standard" / model / prefix / f"fold_{fold}" / "grid_nested" / "output_dict.pkl"


def load_predictions(cohort, model, prefix):
    """Out-of-fold test predictions pooled over the outer folds: hadm_id, y, p. None if incomplete."""
    parts = []
    for fold in range(N_FOLDS):
        f = pred_file(cohort, model, prefix, fold)
        if not f.exists():
            print(f"  [skip] {MODELS[model]}: missing {f}")
            return None
        parts.append(pd.read_pickle(f)[["hadm_id", "Labels", "Prob"]])
    d = pd.concat(parts, ignore_index=True).rename(columns={"Labels": "y", "Prob": "p"})
    if d.hadm_id.max() < 1000:          # RangeIndex written instead of hadm_id (--load_data 1)
        print(f"  [skip] {MODELS[model]}: predictions carry a row index, not hadm_id "
              f"-- re-run this model with --load_data 0 (see the module docstring)")
        return None
    if d.hadm_id.duplicated().any():
        raise ValueError(f"{MODELS[model]} {cohort}: duplicated hadm_id across folds")
    return d


# --------------------------------------------------------------------------- timing

def days_since_chemo(cohort):
    """hadm_id -> whole days from the LAST dated chemotherapy procedure to discharge."""
    codes = pd.read_csv(SUPPORTING_FILES_DIR / "chemo_procedures.csv", sep=";").icd_code.tolist()[:47]
    proc = pd.read_csv(Path(MIMIC_DIR) / "hosp" / "procedures_icd.csv.gz", dtype={"icd_code": str},
                       usecols=["hadm_id", "chartdate", "icd_code"], parse_dates=["chartdate"])
    proc = proc[proc.icd_code.isin(codes)]
    coh = pd.read_csv(SAVED_DATA_DIR / "MIMIC_IV" / "cohorts" / f"{cohort}.csv.gz",
                      usecols=["hadm_id", "subject_id", "dischtime"], parse_dates=["dischtime"])
    pc = proc.merge(coh, on="hadm_id")
    pc = pc[pc.chartdate <= pc.dischtime.dt.normalize()]
    last = pc.groupby("hadm_id").agg(last_chemo=("chartdate", "max"), dischtime=("dischtime", "first"))
    last["days"] = (last.dischtime.dt.normalize() - last.last_chemo).dt.days
    out = last[["days"]].join(coh.set_index("hadm_id")[["subject_id"]])
    assert out.days.notna().all() and (out.days >= 0).all()
    return out.reset_index()


# --------------------------------------------------------------------------- binning

def balanced_day_edges(days, n_bins):
    """Cut points on whole days giving the most balanced bin sizes (exact DP over distinct values).

    Returns the upper bound of each bin; the last is np.inf. Minimises the sum over bins of
    (size - n/n_bins)^2, so the bins hold as close to the same number of admissions as the
    integer day values allow.
    """
    vals, counts = np.unique(np.asarray(days, dtype=int), return_counts=True)
    m = len(vals)
    n_bins = min(n_bins, m)
    cum = np.concatenate([[0], counts.cumsum()])
    target = cum[-1] / n_bins
    cost = (cum[None, :] - cum[:, None] - target) ** 2          # cost[i, j] = bin over vals[i:j]
    INF = np.inf
    dp = np.full((n_bins + 1, m + 1), INF)
    back = np.zeros((n_bins + 1, m + 1), dtype=int)
    dp[0, 0] = 0.0
    for k in range(1, n_bins + 1):
        for j in range(k, m + 1):
            c = dp[k - 1, k - 1:j] + cost[k - 1:j, j]
            i = int(np.argmin(c)) + (k - 1)
            dp[k, j], back[k, j] = c[int(np.argmin(c))], i
    cuts, j = [], m
    for k in range(n_bins, 0, -1):
        i = back[k, j]
        cuts.append(j)
        j = i
    cuts = sorted(cuts)
    return [int(vals[c - 1]) for c in cuts[:-1]] + [np.inf]


def bin_labels(edges):
    out, lo = [], 0
    for hi in edges:
        if hi == np.inf:
            out.append(f"$\\geq {lo}$" if lo else "All")
        else:
            out.append(str(lo) if lo == hi else f"{lo}--{hi}")
            lo = int(hi) + 1
    return out


# --------------------------------------------------------------------------- scoring

def score(y, p, metric):
    if metric == "AUC-ROC":
        return metrics.roc_auc_score(y, p)
    pr, rc, _ = metrics.precision_recall_curve(y, p)
    return metrics.auc(rc, pr)


def cluster_boot(g, rng, metric, n_boot):
    """Patient-clustered bootstrap: resample patients with replacement, keep all their admissions."""
    idx = g.groupby("subject_id").indices
    subj = np.array(list(idx))
    out = []
    for _ in range(n_boot):
        r = np.concatenate([idx[s] for s in rng.choice(subj, len(subj), replace=True)])
        y, p = g.y.values[r], g.p.values[r]
        if y.min() != y.max():
            out.append(score(y, p, metric))
    return np.array(out)


# --------------------------------------------------------------------------- main

def run(models, prefix, n_bins, metric, n_boot, seed):
    rows = []
    for cohort, cohort_name in COHORTS.items():
        timing = days_since_chemo(cohort)
        edges = balanced_day_edges(timing.days, n_bins)
        labels = bin_labels(edges)
        print(f"\n=== {cohort_name}: {len(timing)} admissions with a dated chemotherapy procedure, "
              f"{timing.subject_id.nunique()} patients; day bins {labels}")
        for model in models:
            preds = load_predictions(cohort, model, prefix)
            if preds is None:
                continue
            d = timing.merge(preds, on="hadm_id")
            d["bin"] = pd.cut(d.days, [-np.inf] + edges, labels=labels)
            assert d.bin.notna().all()
            print(f"  {MODELS[model]}: {len(d)} of {len(preds)} predicted admissions have a dated procedure")
            rng = np.random.default_rng(seed)        # one stream per cohort x model
            for b, g in [("All", d)] + [(b, d[d.bin == b].reset_index(drop=True)) for b in labels]:
                bs = cluster_boot(g, rng, metric, n_boot)
                rows.append(dict(cohort=cohort_name, model=MODELS[model], timing=b,
                                 median_days=g.days.median(), n=len(g), patients=g.subject_id.nunique(),
                                 events=int(g.y.sum()), prevalence=g.y.mean(),
                                 value=score(g.y.values, g.p.values, metric),
                                 lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
    return pd.DataFrame(rows)


def latex(df, metric):
    print(f"\n% ---- LaTeX body ({metric}) ----")
    for (cohort, model), sub in df.groupby(["cohort", "model"], sort=False):
        tot = sub.iloc[0]
        print(f"\\multicolumn{{5}}{{@{{}}l}}{{\\textbf{{{cohort}}} ({model}, $n = {tot.n}$, "
              f"{tot.events} events)}} \\\\\n\\addlinespace[2pt]")
        for r in sub.itertuples():
            print(f"{r.timing:<12} & {r.median_days:g} & {r.n} & {r.events} ({100*r.prevalence:.1f}\\%) "
                  f"& {r.value:.3f} ({r.lo:.3f}--{r.hi:.3f}) \\\\")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["catboost"], choices=list(MODELS),
                   help="models of the run to stratify (default: catboost)")
    p.add_argument("--prefix", default="full_run", help="run prefix under results/ (default: full_run)")
    p.add_argument("--bins", type=int, default=5, help="number of day bins (default: 5)")
    p.add_argument("--metric", default="AUC-ROC", choices=["AUC-ROC", "AUC-PRC"])
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=None, help="CSV to write (default: saved_data/MIMIC_IV/chemo_timing.csv)")
    a = p.parse_args()

    df = run(a.models, a.prefix, a.bins, a.metric, a.n_boot, a.seed)
    if df.empty:
        sys.exit("No predictions found: check --prefix and the note on --load_data in the module docstring.")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print("\n" + df.round(3).to_string(index=False))
    out = Path(a.out) if a.out else SAVED_DATA_DIR / "MIMIC_IV" / "chemo_timing.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    latex(df, a.metric)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
