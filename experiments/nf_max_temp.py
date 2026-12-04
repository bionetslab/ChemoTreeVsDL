"""
Label check for the MIMIC-IV neutropenic fever (NF) cohort: maximum body temperature during the NF event of each positive.

The NF readmissions of each positive admission are found as in experiments/nf_min_anc.py (cohort_neutropenic_fever.ipynb
rules: within 30 days after discharge, before the next chemo readmission, coded with R50* and D70*). Their temperatures
come from the ICU charted vital signs (icu/chartevents: 223762 Temperature Celsius, 223761 Temperature Fahrenheit
converted to Celsius; implausible values dropped as in the MIMIC-code vitalsign concept), so only NF readmissions with
an ICU stay can have a temperature.

The maximum temperature is graded as CTCAE fever (degrees C): '0' < 38.0, grade 1 [38.0, 39.0], grade 2 (39.0, 40.0],
'3-4' > 40.0 (grades 3 and 4 differ by duration, not assessed); the IDSA single-reading threshold >= 38.3 is also reported.

Output: saved_data/MIMIC_IV/label_checks/mimic_cohort_NF_30_days_max_temp.csv
    hadm_id (positive index admission), icu (1 if an NF readmission had an ICU stay), max_temp (NaN if no temperature),
    n_temp (# temperature values), fever_grade (empty if no temperature)
and mimic_cohort_NF_30_days_max_temp_stats.csv with: positives, with ICU stay, with temperature, n and % per grade and
>= 38.3 (of those with temperature), median/IQR.

    MIMIC_DIR=/path/to/mimiciv/ python experiments/nf_max_temp.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parent))
from config.constants import MIMIC_DIR, SAVED_DATA_DIR
from nf_min_anc import nf_readmissions, DAYS

COHORT = f'mimic_cohort_NF_{DAYS}_days'
TEMP_C, TEMP_F = 223762, 223761
GRADES = ['0', '1', '2', '3-4']  # CTCAE fever by max temperature: < 38.0, <= 39.0, <= 40.0, > 40.0


def read_temperatures(hadm_ids):
    """Charted temperatures (degrees C) of the given admissions, from icu/chartevents (read in chunks)."""
    chunks = []
    for chunk in pd.read_csv(Path(MIMIC_DIR) / 'icu' / 'chartevents.csv.gz', usecols=['hadm_id', 'itemid', 'valuenum'],
                             chunksize=10_000_000):
        chunk = chunk[chunk.itemid.isin([TEMP_C, TEMP_F]) & chunk.hadm_id.isin(hadm_ids)].dropna(subset=['valuenum'])
        chunks.append(chunk)
    t = pd.concat(chunks, ignore_index=True)
    # plausible ranges as in mimic-code (concepts/measurement/vitalsign): F 70-120, C 10-50
    f = (t.itemid == TEMP_F) & (t.valuenum > 70) & (t.valuenum < 120)
    c = (t.itemid == TEMP_C) & (t.valuenum > 10) & (t.valuenum < 50)
    t.loc[f, 'valuenum'] = (t.loc[f, 'valuenum'] - 32) / 1.8
    return t[f | c]


def main():
    data_dir = SAVED_DATA_DIR / 'MIMIC_IV'
    cohort = pd.read_csv(data_dir / 'cohorts' / f'{COHORT}.csv.gz', parse_dates=['admittime', 'dischtime'])
    adms = pd.read_csv(data_dir / 'cohorts' / 'mimic_cancer_chemo_cohort.csv.gz', parse_dates=['admittime', 'dischtime'])
    diag = pd.read_csv(Path(MIMIC_DIR) / 'hosp' / 'diagnoses_icd.csv.gz', usecols=['hadm_id', 'icd_code'], dtype={'icd_code': str})
    fever = diag.loc[diag.icd_code.str.startswith('R50', na=False), 'hadm_id']
    neutropenia = diag.loc[diag.icd_code.str.startswith('D70', na=False), 'hadm_id']
    adms['NF'] = (adms.hadm_id.isin(fever) & adms.hadm_id.isin(neutropenia)).astype(int)
    # readmissions: admittime > dischtime (strict), <= dischtime + 30 days (as in the MIMIC notebook)
    window = lambda a, x: a[(a.admittime > x.dischtime) & (a.admittime <= x.dischtime + pd.Timedelta(days=DAYS))]

    # NF readmissions of each positive (and consistency with the saved label)
    adms_by_subj = dict(tuple(adms.groupby('subject_id')))
    nf_of, inconsistent = {}, 0
    for x in cohort.itertuples(index=False):
        nf = nf_readmissions(adms_by_subj[x.subject_id], x, window)
        inconsistent += int(len(nf) > 0) != x.label
        if x.label == 1:
            nf_of[x.hadm_id] = nf.hadm_id.tolist()
    if inconsistent:
        print(f"WARNING: NF readmissions recomputed here disagree with the saved label for {inconsistent} admissions")
    nf_hadms = [h for hs in nf_of.values() for h in hs]
    print(f"{COHORT}: {len(cohort)} admissions, {len(nf_of)} positive, {len(nf_hadms)} NF readmissions")

    icu_hadms = set(pd.read_csv(Path(MIMIC_DIR) / 'icu' / 'icustays.csv.gz', usecols=['hadm_id']).hadm_id)
    print("Reading icu/chartevents (temperatures of the NF readmissions)...")
    temps = read_temperatures(nf_hadms)
    temp_by_hadm = {h: g.valuenum.values for h, g in temps.groupby('hadm_id')}

    rows = []
    for h, hs in nf_of.items():
        values = np.concatenate([temp_by_hadm.get(r, np.array([])) for r in hs]) if hs else np.array([])
        rows.append((h, int(any(r in icu_hadms for r in hs)), values.max() if len(values) else np.nan, len(values)))
    out = pd.DataFrame(rows, columns=['hadm_id', 'icu', 'max_temp', 'n_temp'])
    out['fever_grade'] = pd.cut(out.max_temp, [-np.inf, 38.0, 39.0, 40.0, np.inf], right=True, labels=GRADES)
    out.loc[out.max_temp == 38.0, 'fever_grade'] = '1'  # grade 1 starts at 38.0 (inclusive)

    m = out.max_temp.dropna()
    stats = {'positives': len(out), 'with ICU stay': int(out.icu.sum()), 'with temperature': len(m)}
    for g in GRADES:
        n = int((out.fever_grade == g).sum())
        stats[f'grade {g} n'], stats[f'grade {g} %'] = n, 100 * n / len(m) if len(m) else np.nan
    stats.update({
        '>= 38.3 n': int((m >= 38.3).sum()),
        '>= 38.3 %': 100 * (m >= 38.3).mean() if len(m) else np.nan,
        'median max temp': m.median(),
        'Q1 max temp': m.quantile(0.25),
        'Q3 max temp': m.quantile(0.75),
    })
    out_dir = data_dir / 'label_checks'
    out_dir.mkdir(exist_ok=True)
    out.to_csv(out_dir / f'{COHORT}_max_temp.csv', index=False)
    pd.DataFrame([stats]).to_csv(out_dir / f'{COHORT}_max_temp_stats.csv', index=False)
    for k, v in stats.items():
        print(f"  {k:<18} {v:.2f}" if isinstance(v, float) else f"  {k:<18} {v}")
    print(f"  (% of positives with a temperature in the NF readmissions)\nSaved {out_dir / f'{COHORT}_max_temp.csv'}")


if __name__ == "__main__":
    main()
