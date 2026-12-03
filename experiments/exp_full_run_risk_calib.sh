#!/bin/bash
# Refit for recalibration, after the risk-mode nested run (experiments/exp_full_run_risk.sh) with the same prefix:
# the best configuration of each outer fold is refitted on the train split only (val split left out) and its
# val and test predictions are saved; the val predictions are used to fit the recalibration of the test predictions.
#   ML models: training.ml.ml_calib -> non_time_series/<model>/<prefix>_calib/fold_k/{val,test}_predictions.pkl
#              (best model of <prefix>/fold_k/model.joblib, saved feature matrices; checks that the best model
#               reproduces the saved test predictions of the nested run)
#   TS models: --grid calib -> time_series/standard/<model>/<prefix>/fold_k/grid_calib/output_dict{,_val}.pkl
#              (best config and epochs from <prefix>/fold_k/grid_nested/grid_results.csv, fixed epochs, no early stopping)
# Nothing of the nested run is overwritten.
# Usage: bash experiments/exp_full_run_risk_calib.sh [cohort|all] [model|ml|ts|all] [prefix]
#   bash experiments/exp_full_run_risk_calib.sh uker_cohort_NF_30_days            # all models, one cohort
#   bash experiments/exp_full_run_risk_calib.sh uker_cohort_aplasia_45_days ml    # only ML models
#   bash experiments/exp_full_run_risk_calib.sh uker_cohort_NF_30_days strats     # one model
#   LOAD_DATA=0 bash experiments/exp_full_run_risk_calib.sh ...                   # ML: rebuild the feature matrices
cd "$(dirname "$0")/.."

cohorts="mimic_cohort_aplasia_45_days mimic_cohort_NF_30_days uker_cohort_aplasia_45_days uker_cohort_NF_30_days"
ml_models="logistic_regression random_forest gradient_boosting xgboost catboost"
ts_models="mlp gru lstm tcn sand grud interpnet strats"
[ -n "$1" ] && [ "$1" != all ] && cohorts="$1"
case "${2:-all}" in
    all) ;;
    ml)  ts_models="" ;;
    ts)  ml_models="" ;;
    *)   if [[ " $ml_models " == *" $2 "* ]]; then ml_models="$2"; ts_models=""; else ml_models=""; ts_models="$2"; fi ;;
esac
prefix="${3:-full_run_risk}"
failed=()

for cohort in $cohorts; do
    # MIMIC-IV: 100 most frequent labs; UKEr: all labs (as in the nested run)
    if [[ "$cohort" == mimic_* ]]; then
        dataset=MIMIC_IV; feature_selection=1; feature_threshold="--feature_threshold"
    else
        dataset=UKEr; feature_selection=0; feature_threshold=""
    fi

    # ML models: all folds in one call
    for model in $ml_models; do
        python -m training.ml.ml_calib \
            --dataset $dataset \
            --cohort $cohort \
            --model_type $model \
            --feature_selection $feature_selection \
            --load_data ${LOAD_DATA:-1} \
            --source_prefix $prefix \
            || failed+=("$cohort $model")
    done

    # TS models: one call per outer fold
    for model in $ts_models; do
        for fold in ${FOLDS:-0 1 2 3 4}; do
            python -m training.ts.main \
                --dataset $dataset \
                --cohort $cohort \
                --fold $fold \
                --model_type $model \
                $feature_threshold \
                --static_threshold 0 \
                --hid_dim_demo 32 \
                --grid calib \
                --risk \
                --prefix $prefix \
                || failed+=("$cohort $model fold $fold")
        done
    done
done

if [ ${#failed[@]} -gt 0 ]; then
    echo "FAILED (${#failed[@]}):"; printf '  %s\n' "${failed[@]}"; exit 1
fi
echo "all calibration refits done"
