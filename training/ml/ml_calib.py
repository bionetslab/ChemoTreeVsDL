"""
Refit for recalibration: for each outer fold, the best model of the nested-CV run (<model>/<source_prefix>/fold_k/model.joblib)
is cloned (same hyperparameters) and refitted on the train split only (without the val split), and its val and test
predictions are saved (<model>/<prefix>/fold_k/{val,test}_predictions.pkl: hadm_id, Labels, Prob).
The val predictions are used to fit the recalibration, which is then applied to the test predictions.

    python -m training.ml.ml_calib --cohort mimic_cohort_NF_30_days --model_type catboost --feature_selection 1
"""

import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from config.constants import SAVED_DATA_DIR
from training.ml.ml_main import MLTrainingPipeline


def save_predictions(labels, prob, path):
    pd.DataFrame({'hadm_id': np.asarray(labels.index), 'Labels': np.asarray(labels).astype(int), 'Prob': prob}).to_pickle(path)


def main():
    parser = argparse.ArgumentParser(description="Refit the best nested-CV model on the train split, save val and test predictions")
    parser.add_argument('--dataset', type=str, default='MIMIC_IV')
    parser.add_argument('--cohort', type=str, default='mimic_cohort_NF_30_days')
    parser.add_argument('--model_type', type=str, required=True,
                        choices=['logistic_regression', 'random_forest', 'gradient_boosting', 'xgboost', 'catboost'])
    parser.add_argument('--feature_selection', type=lambda x: bool(int(x)), default=False)
    parser.add_argument('--load_data', type=lambda x: bool(int(x)), default=False,
                        help='1: use the saved feature matrices, 0: rebuild them')
    parser.add_argument('--source_prefix', type=str, default='full_run_risk', help='nested-CV run with the best models')
    parser.add_argument('--prefix', type=str, default=None, help='output run (default: <source_prefix>_calib)')
    parser.add_argument('--num_folds', type=int, default=5)
    parser.add_argument('--label', type=str, default='label', help='Target column of the cohort file')
    args = parser.parse_args()
    args.prefix = args.prefix or f"{args.source_prefix}_calib"

    pipeline = MLTrainingPipeline(
        target_cohort=args.cohort, saved_data_path=SAVED_DATA_DIR / args.dataset, model_type=args.model_type,
        feature_combination_method='concatenate', oversampling_method='none',
        feature_selection_boolen=args.feature_selection, training_data_type=['LAB', 'DEMO'],
        load_training_data_boolen=args.load_data, grid_search_boolen=False, num_folds=args.num_folds,
        prefix=args.prefix, risk=True, label=args.label)
    log, trainer = pipeline.log, pipeline.trainer
    source = pipeline.paths.results.parent / args.source_prefix
    log(f"Refit for recalibration: best models from {source}, train split only, val + test predictions saved")
    log("Command-line arguments:\n" + "\n".join(f"  {k}: {v}" for k, v in vars(args).items()))

    for fold in range(args.num_folds):
        log("========================== FOLD {0:2d} =========================".format(fold))
        X_train, Y_train, X_test, Y_test, X_val, Y_val, _, _ = pipeline.data_loader.load_and_process_data(fold, args.load_data)
        fold_dir = trainer._fold_dir(fold)

        best = joblib.load(source / f"fold_{fold}" / "model.joblib")
        X_train_p, X_val_p = trainer._preprocess_data(X_train, X_val, args.model_type, 'concatenate')
        _, X_test_p = trainer._preprocess_data(X_train, X_test, args.model_type, 'concatenate')

        # check that the matrices are the ones of the nested run: its best model reproduces its test predictions
        # (preprocessing fitted on train+val as in the nested refit)
        saved = pd.read_pickle(source / f"fold_{fold}" / "test_predictions.pkl")
        assert (saved.hadm_id.values == np.asarray(Y_test.index)).all(), "test admissions differ from the nested run"
        _, X_test_dev = trainer._preprocess_data(pd.concat([X_train, X_val], ignore_index=True), X_test,
                                                 args.model_type, 'concatenate')
        max_diff = np.abs(best.predict_proba(X_test_dev)[:, 1] - saved.Prob.values).max()
        assert max_diff < 1e-6, f"nested-run model does not reproduce its test predictions (max diff {max_diff})"

        model = clone(best)
        if args.model_type == 'catboost':
            model.set_params(train_dir=str(fold_dir))
        log(f"Params: {model.get_params()}")
        log(f"# train {len(Y_train)} (pos {int(Y_train.sum())}), val {len(Y_val)} (pos {int(Y_val.sum())}), "
            f"test {len(Y_test)} (pos {int(Y_test.sum())})")
        model.fit(X_train_p, Y_train)

        prob_val, prob_test = model.predict_proba(X_val_p)[:, 1], model.predict_proba(X_test_p)[:, 1]
        save_predictions(Y_val, prob_val, fold_dir / 'val_predictions.pkl')
        save_predictions(Y_test, prob_test, fold_dir / 'test_predictions.pkl')
        log(f"Fold {fold}: val AUROC {roc_auc_score(Y_val, prob_val):.4f}, test AUROC {roc_auc_score(Y_test, prob_test):.4f} "
            f"(nested refit on train+val: {roc_auc_score(saved.Labels, saved.Prob):.4f})")


if __name__ == "__main__":
    main()
