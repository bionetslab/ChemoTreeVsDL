"""
Sensitivity analysis of the aplasia outcome (UKEr): component labels for the fixed aplasia cohort.
    python experiments/uker_aplasia_component_labels.py
"""

import shutil
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config.constants import UKER_DIR, SAVED_DATA_DIR

DATA_DIR = SAVED_DATA_DIR / 'UKEr'
DAYS = 45
COHORT = f"uker_cohort_aplasia_{DAYS}_days"
LABELS = ['anc_only', 'tr_only', 'anc_tr_both']


def read_SQL(query, params):
    with sqlite3.connect(UKER_DIR) as conn:
        return pd.read_sql(query, conn, params=params)


def first_valid(times, first_chemo):
    """Earliest event time, counted only if before the first chemo readmission (as in split_aplasia_cases)."""
    if len(times) == 0:
        return np.nan
    t = times.min()
    return t if (np.isnan(first_chemo) or t < first_chemo) else np.nan


def main():
    cohort_path = DATA_DIR / 'cohorts' / f'{COHORT}.csv.gz'
    cohort = pd.read_csv(cohort_path, compression='gzip')
    cohort = cohort.drop(columns=[c for c in LABELS if c in cohort.columns])  # rerun: recompute
    print(f"Fixed cohort: {len(cohort)} admissions, {int(cohort.label.sum())} positive (composite)")

    # all admissions of the cancer-chemo patients (readmissions, chemo and transfusion flags), as in the notebook
    adms = pd.read_csv(DATA_DIR / 'cohorts' / 'uker_cancer_chemo_cohort.csv.gz', compression='gzip')
    transfusion_codes = read_SQL("SELECT id FROM ops WHERE code LIKE ?", ['8-800%'])['id'].tolist()
    fids_tr = read_SQL(f"SELECT fid FROM fall_ops WHERE ops IN ({', '.join(['?'] * len(transfusion_codes))})",
                       transfusion_codes)['fid'].unique()
    adms['transfusion'] = adms['hadm_id'].isin(fids_tr).astype(int)

    # ANC < 0.5 measurements (LOINC 751-8), max per timestamp as in the notebook
    anc_itemids = read_SQL("SELECT id, code FROM loinc WHERE code IN (?)", ['751-8'])['id'].tolist()
    labs = pd.read_csv(DATA_DIR / 'features' / 'uker_cancer_chemo_cohort_labs.csv.gz', compression='gzip')
    labs = labs[labs['itemid'].isin(anc_itemids)]
    labs = labs.groupby(['subject_id', 'hadm_id', 'itemid', 'charttime'])['valuenum'].max().reset_index()
    anc_low = labs.loc[labs['valuenum'] < 0.5, ['subject_id', 'charttime']]
    print(f"ANC itemids: {anc_itemids}, transfusion admissions in the cancer-chemo cohort: {adms.transfusion.sum()}")

    anc_by_subj = {s: g['charttime'].values for s, g in anc_low.groupby('subject_id')}
    adms_by_subj = {s: g for s, g in adms.groupby('subject_id')}

    rows = []
    for x in cohort.itertuples(index=False):
        start, end = x.dischtime, x.dischtime + DAYS
        a = adms_by_subj[x.subject_id]
        window = a[(a['admittime'] >= start) & (a['admittime'] <= end)]
        # next chemo readmission (other admission), as in split_aplasia_cases
        chemo_readm = window[(window['hadm_id'] != x.hadm_id) & (window['chemo'] == 1)]['admittime']
        first_chemo = chemo_readm.min() if len(chemo_readm) else np.nan
        # components, as in after_admission_aplasia_occurrence
        anc_t = anc_by_subj.get(x.subject_id, np.array([]))
        anc_t = anc_t[(anc_t >= start) & (anc_t <= end)]
        tr_t = window.loc[window['transfusion'] == 1, 'admittime'].values
        t_anc, t_tr = first_valid(anc_t, first_chemo), first_valid(tr_t, first_chemo)
        rows.append((x.hadm_id, int(not np.isnan(t_anc)), int(not np.isnan(t_tr)),
                     int(not np.isnan(first_valid(np.concatenate([anc_t, tr_t]), first_chemo)))))
    comp = pd.DataFrame(rows, columns=['hadm_id', 'anc_only', 'tr_only', 'composite'])
    comp['anc_tr_both'] = comp['anc_only'] & comp['tr_only']

    # checks: the recomputed composite reproduces the saved label, and the components add up to it
    check = cohort[['hadm_id', 'label']].merge(comp, on='hadm_id', validate='one_to_one')
    n_diff = int((check['label'] != check['composite']).sum())
    assert n_diff == 0, f"recomputed composite differs from the saved label for {n_diff} admissions (inputs changed?)"
    assert ((check['anc_only'] | check['tr_only']) == check['label']).all()

    # summary
    n, pos = len(check), int(check.label.sum())
    print(f"\n{'label':<12} {'positives':>9} {'prevalence':>10}")
    for c in ['label'] + LABELS:
        print(f"{c:<12} {int(check[c].sum()):>9} {check[c].mean():>10.3%}")
    print(f"\nComposite positives ({pos}): ANC only {int(((check.anc_only == 1) & (check.tr_only == 0)).sum())}, "
          f"transfusion only {int(((check.anc_only == 0) & (check.tr_only == 1)).sum())}, both {int(check.anc_tr_both.sum())}")
    fold_dir = DATA_DIR / 'folds' / COHORT
    if fold_dir.exists():
        print("\nPositives per outer fold (train / val / test):")
        y = check.set_index('hadm_id')
        for f in sorted(fold_dir.glob('fold_*.pkl')):
            splits = pd.read_pickle(f)
            print(f"  {f.stem}: " + " | ".join(
                f"{c} " + " / ".join(str(int(y.loc[y.index.intersection(s[:, 1]), c].sum())) for s in splits)
                for c in ['label'] + LABELS))

    # save: cohort rows and columns unchanged, component labels added
    backup = cohort_path.with_name(cohort_path.name + '.bak')
    if not backup.exists():
        shutil.copy2(cohort_path, backup)
        print(f"\nBackup: {backup}")
    out = cohort.merge(comp[['hadm_id'] + LABELS], on='hadm_id', how='left', validate='one_to_one')
    assert len(out) == n and out[LABELS].notna().all().all()
    out.to_csv(cohort_path, index=False, compression='gzip')
    print(f"Saved {cohort_path} with columns {LABELS}")


if __name__ == "__main__":
    main()
