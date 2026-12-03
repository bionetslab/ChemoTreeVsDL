#!/bin/bash
# Full run in risk mode: nested 5x3 CV with grid search, VMD features, 24h bins,
# without class weights in the loss and without resampling (--risk; NF batches stratified, not rebalanced).
#   ML models: no oversampling, grid from config/model_params.yaml (class weights fixed to neutral),
#              feature matrices rebuilt in every run (--load_data 0) so test predictions carry hadm_id
#   TS models (incl. MLP): grid from config/ts_config_params.yaml (pos_class_weight fixed to 1)
# Usage: bash experiments/exp_full_run_risk.sh [cohort|all] [model|ml|ts|all] [prefix]
#   bash experiments/exp_full_run_risk.sh                      # everything
#   bash experiments/exp_full_run_risk.sh all ml               # only ML models (run in parallel with 'ts')
#   bash experiments/exp_full_run_risk.sh all ts               # only TS models
#   bash experiments/exp_full_run_risk.sh mimic_cohort_NF_30_days catboost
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

for cohort in $cohorts; do
    # MIMIC-IV: 100 most frequent labs; UKEr: all labs
    if [[ "$cohort" == mimic_* ]]; then
        dataset=MIMIC_IV; feature_selection=1; feature_threshold="--feature_threshold"
    else
        dataset=UKEr; feature_selection=0; feature_threshold=""
    fi

    # ML models
    for model in $ml_models; do
        python -m training.ml.ml_main \
            --action train \
            --dataset $dataset \
            --cohort $cohort \
            --model_type $model \
            --feature_selection $feature_selection \
            --grid_search 1 \
            --load_data 0 \
            --risk \
            --prefix $prefix
    done

    # TS models
    for model in $ts_models; do
        for fold in ${FOLDS:-0 1 2 3 4}; do   # FOLDS="2" runs one outer fold (used by the Slurm array)
            python -m training.ts.main \
                --dataset $dataset \
                --cohort $cohort \
                --fold $fold \
                --model_type $model \
                $feature_threshold \
                --static_threshold 0 \
                --hid_dim_demo 32 \
                --grid nested \
                --risk \
                --prefix $prefix
        done
    done
done
