"""Table S2: aplasia label sensitivity (UKEr), AUC-ROC and AUC-PRC (mean and std over the 5 outer folds)
for models retrained on the component labels of the aplasia definition (experiments/exp_label_sensitivity.sh).
ML models: fixed best parameters; DL models: grid_best_epochs (epochs by early stopping on the val split, retrained on train+val).

Usage:  python -m plots.tableS2_label_sensitivity
Output: LaTeX rows printed (missing model/label combinations as --)
"""
import numpy as np
import pandas as pd

from config.constants import PROJECT_ROOT

RESULTS = PROJECT_ROOT / "results" / "aplasia_label_sensitivity.csv"
TARGETS = ["label_sens_anc_only", "label_sens_tr_only", "label_sens_anc_tr_both"]
GROUPS = [("non-temporal models", ["LR", "MLP", "RF", "GB", "XGB", "CatB"]),
          ("temporal models (regular TS)", ["GRU", "LSTM", "TCN", "SAnD"]),
          ("temporal models (irregular TS)", ["InterpNet", "GRU-D", "STraTS"])]
METRICS = ["AUC-ROC", "AUC-PRC"]


def main():
    d = pd.read_csv(RESULTS, index_col=0)
    d = d[d.Grid.isin(["none", "grid_best_epochs"])]  # ML: fixed best parameters; DL: best_epochs
    stats = d.groupby(["Target", "Model"])[METRICS].agg(["mean", lambda x: x.std(ddof=1), "count"])
    incomplete = stats[(stats.xs("count", axis=1, level=1) != 5).any(axis=1)]
    if len(incomplete):
        print("WARNING: not 5 folds for", list(incomplete.index))
    best = {(t, m): stats.loc[t][(m, "mean")].max() for t in TARGETS for m in METRICS}

    def cell(t, model, m):
        if (t, model) not in stats.index:
            return "--"
        mean, std = stats.loc[(t, model), (m, "mean")], stats.loc[(t, model), (m, "<lambda_0>")]
        txt = f"{mean:.3f}"
        return (f"\\textbf{{{txt}}}" if np.isclose(round(mean, 3), round(best[(t, m)], 3)) else txt) + f" ± {std:.3f}"

    for title, models in GROUPS:
        print(f"\\midrule\n& \\multicolumn{{6}}{{c}}{{\\textbf{{{title}}}}}\\\\")
        for model in models:
            print(f"{model} & " + " & ".join(cell(t, model, m) for t in TARGETS for m in METRICS) + " \\\\")


if __name__ == "__main__":
    main()
