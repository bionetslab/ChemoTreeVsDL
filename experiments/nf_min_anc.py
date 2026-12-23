"""
Label check for the neutropenic fever (NF) cohorts: minimum ANC during the NF event of each positive admission.
ANC window (--window):
    stay      only during the qualifying NF readmissions
    followup  (default) from the index discharge to the discharge of the last qualifying NF readmission
    full      the whole outcome window: from the index discharge to 30 days later or the next chemo admission,
              whichever first; the end is exclusive, so measurements on the day of that admission are left out
    all       the three above
    MIMIC_DIR=/path/to/mimiciv/ python experiments/nf_min_anc.py --dataset MIMIC_IV
    UKER_DIR=/path/to/db python experiments/nf_min_anc.py --dataset UKEr
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config.constants import MIMIC_DIR, UKER_DIR, SAVED_DATA_DIR

DAYS = 30
GRADES = ['4', '3', '2', '0-1']  # CTCAE neutrophil count decreased, by min ANC: < 0.5, < 1.0, < 1.5, >= 1.5


def read_SQL(query, params=()):
    with sqlite3.connect(UKER_DIR) as conn:
        return pd.read_sql(query, conn, params=list(params))


def load_mimic(data_dir):
    """Admissions with NF flag (times as datetimes), ANC measurements, window functions as in the MIMIC notebook."""
    adms = pd.read_csv(data_dir / 'cohorts' / 'mimic_cancer_chemo_cohort.csv.gz', parse_dates=['admittime', 'dischtime'])
    diag = pd.read_csv(Path(MIMIC_DIR) / 'hosp' / 'diagnoses_icd.csv.gz', usecols=['hadm_id', 'icd_code'], dtype={'icd_code': str})
    fever = diag.loc[diag.icd_code.str.startswith('R50', na=False), 'hadm_id']
    neutropenia = diag.loc[diag.icd_code.str.startswith('D70', na=False), 'hadm_id']
    adms['NF'] = (adms.hadm_id.isin(fever) & adms.hadm_id.isin(neutropenia)).astype(int)

    items = pd.read_csv(Path(MIMIC_DIR) / 'hosp' / 'd_labitems.csv.gz')
    anc_itemids = items.loc[items['label'].str.lower() == 'absolute neutrophil count', 'itemid'].tolist()
    labs = pd.read_csv(data_dir / 'features' / 'mimic_cancer_chemo_cohort_labs.csv.gz', parse_dates=['charttime'])
    # readmissions: admittime > dischtime (strict), <= dischtime + 30 days
    window = lambda a, x: a[(a.admittime > x.dischtime) & (a.admittime <= x.dischtime + pd.Timedelta(days=DAYS))]
    return adms, labs, anc_itemids, window


def load_uker(data_dir):
    """Admissions with NF flag (times in days), ANC measurements, window functions as in the UKEr notebook."""
    adms = pd.read_csv(data_dir / 'cohorts' / 'uker_cancer_chemo_cohort.csv.gz')
    icd = lambda code: read_SQL("SELECT DISTINCT fall_icd.fid FROM icd JOIN fall_icd ON icd.id = fall_icd.icd "
                                "WHERE icd.code LIKE ?", [code])['fid']
    adms['NF'] = (adms.hadm_id.isin(icd('R50%')) & adms.hadm_id.isin(icd('D70%'))).astype(int)

    anc_itemids = read_SQL("SELECT id FROM loinc WHERE code = ?", ['751-8'])['id'].tolist()
    labs = pd.read_csv(data_dir / 'features' / 'uker_cancer_chemo_cohort_labs.csv.gz')
    # readmissions: other admission, admittime >= dischtime, <= dischtime + 30 days
    window = lambda a, x: a[(a.hadm_id != x.hadm_id) & (a.admittime >= x.dischtime) & (a.admittime <= x.dischtime + DAYS)]
    return adms, labs, anc_itemids, window


def nf_readmissions(a, x, window):
    """NF readmissions that make x positive: readmissions within 30 days before the first chemo readmission, with NF."""
    sub = window(a, x).sort_values('admittime')
    if (sub.chemo == 1).any():
        sub = sub[:(sub.chemo == 1).values.argmax()]
    return sub[sub.NF == 1]


def next_chemo_or_end(a, x, window, days):
    """End of the outcome window of x: index discharge + 30 days, or the admission of the next chemo if earlier."""
    sub = window(a, x)
    end = x.dischtime + days
    return min(end, sub.loc[sub.chemo == 1, 'admittime'].min()) if (sub.chemo == 1).any() else end


def run(dataset, anc_window='followup'):
    data_dir = SAVED_DATA_DIR / dataset
    prefix = 'mimic' if dataset == 'MIMIC_IV' else 'uker'
    cohort_name = f'{prefix}_cohort_NF_{DAYS}_days'
    cohort = pd.read_csv(data_dir / 'cohorts' / f'{cohort_name}.csv.gz')
    adms, labs, anc_itemids, window = (load_mimic if dataset == 'MIMIC_IV' else load_uker)(data_dir)
    if dataset == 'MIMIC_IV':
        cohort[['admittime', 'dischtime']] = cohort[['admittime', 'dischtime']].apply(pd.to_datetime)
    days = pd.Timedelta(days=DAYS) if dataset == 'MIMIC_IV' else DAYS
    anc = labs[labs.itemid.isin(anc_itemids)]
    print(f"\n===== {dataset}: {cohort_name}, {len(cohort)} admissions, {int(cohort.label.sum())} positive; window {anc_window}; "
          f"ANC itemids {anc_itemids}, {len(anc)} ANC values")

    adms_by_subj = dict(tuple(adms.groupby('subject_id')))
    anc_by_subj = {s: g[['charttime', 'valuenum']] for s, g in anc.groupby('subject_id')}
    rows, inconsistent = [], 0
    for x in cohort.itertuples(index=False):
        nf = nf_readmissions(adms_by_subj[x.subject_id], x, window)
        inconsistent += int(len(nf) > 0) != x.label
        if x.label != 1:
            continue
        values = []
        a = anc_by_subj.get(x.subject_id)
        if a is not None:
            # closed: the span ends on a discharge day, which belongs to the stay; open: it ends where the
            # next cycle starts, and a count drawn that day reflects the recovery before it, not the NF event
            if anc_window == 'stay':  # each qualifying NF readmission
                spans = [(s, e, True) for s, e in zip(nf.admittime, nf.dischtime)]
            elif anc_window == 'followup':  # index discharge -> end of the last qualifying NF readmission
                spans = [(x.dischtime, nf.dischtime.max(), True)]
            else:  # full: index discharge -> 30 days later or the next chemo admission (exclusive)
                spans = [(x.dischtime, next_chemo_or_end(adms_by_subj[x.subject_id], x, window, days), False)]
            for start, end, closed in spans:
                before_end = (a.charttime <= end) if closed else (a.charttime < end)
                values.append(a.valuenum[(a.charttime >= start) & before_end].values)
        values = np.concatenate(values) if values else np.array([])
        rows.append((x.hadm_id, values.min() if len(values) else np.nan, len(values)))
    if inconsistent:
        print(f"WARNING: NF readmissions recomputed here disagree with the saved label for {inconsistent} admissions")

    out = pd.DataFrame(rows, columns=['hadm_id', 'min_anc', 'n_anc'])
    out['grade'] = pd.cut(out.min_anc, [-np.inf, 0.5, 1.0, 1.5, np.inf], right=False, labels=GRADES)
    m = out.min_anc.dropna()
    stats = {'positives': len(out), 'with ANC': len(m), 'without ANC': len(out) - len(m)}
    for g in GRADES:
        n = int((out.grade == g).sum())
        stats[f'grade {g} n'], stats[f'grade {g} %'] = n, 100 * n / len(m) if len(m) else np.nan
    stats.update({
        'median min ANC': m.median(),
        'Q1 min ANC': m.quantile(0.25),
        'Q3 min ANC': m.quantile(0.75),
    })
    out_dir = data_dir / 'label_checks'
    out_dir.mkdir(exist_ok=True)
    out.to_csv(out_dir / f'{cohort_name}_min_anc_{anc_window}.csv', index=False)
    pd.DataFrame([stats]).to_csv(out_dir / f'{cohort_name}_min_anc_{anc_window}_stats.csv', index=False)
    for k, v in stats.items():
        print(f"  {k:<18} {v:.2f}" if isinstance(v, float) else f"  {k:<18} {v}")
    print(f"  (% of positives with ANC in the window)\nSaved {out_dir / f'{cohort_name}_min_anc_{anc_window}.csv'}")


def main():
    parser = argparse.ArgumentParser(description="Minimum ANC during the NF event of positive NF admissions")
    parser.add_argument('--dataset', choices=['MIMIC_IV', 'UKEr', 'all'], default='all')
    parser.add_argument('--window', choices=['stay', 'followup', 'full', 'all'], default='followup',
                        help='stay: qualifying NF readmissions; followup: index discharge -> end of the last one; '
                             'full: index discharge -> 30 days or next chemo admission; all: the three')
    args = parser.parse_args()
    for dataset in (['MIMIC_IV', 'UKEr'] if args.dataset == 'all' else [args.dataset]):
        for w in (['stay', 'followup', 'full'] if args.window == 'all' else [args.window]):
            run(dataset, w)


if __name__ == "__main__":
    main()
