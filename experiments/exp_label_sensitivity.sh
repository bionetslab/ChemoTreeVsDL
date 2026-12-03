#!/bin/bash
# Sensitivity analysis of the outcome definition: all models retrained on alternative label columns of the same cohort
# (same admissions, outer folds and features), with the fixed best parameters of the cohort, VMD features, 24h bins.
# Label columns added by experiments/uker_aplasia_component_labels.py (run it first); 'label' (composite) is the reference.
#   ML models: config/ml_config_params_best.yaml (--grid_search 0), minority oversampling, matrices rebuilt per run
#   TS models: config/ts_config_params_best.yaml, two modes, both saved (grid_best/ and grid_best_epochs/):
#     --grid best        : train+val, fixed number of epochs from the config
#     --grid best_epochs : epochs found with early stopping on the val split, then retrained on train+val
# Results of each label in their own run folder: <prefix>_<label> (e.g. label_sens_anc_only).
# Usage: bash experiments/exp_label_sensitivity.sh [cohort] [model|ml|ts|all] [prefix]
#   bash experiments/exp_label_sensitivity.sh                                         # UKEr aplasia, all models, all labels
#   bash experiments/exp_label_sensitivity.sh uker_cohort_aplasia_45_days ml          # only ML models
#   LABELS="anc_only" bash experiments/exp_label_sensitivity.sh uker_cohort_aplasia_45_days gru
#   FOLDS="2" bash experiments/exp_label_sensitivity.sh ... # TS: one outer fold
cd "$(dirname "$0")/.."

cohort="${1:-uker_cohort_aplasia_45_days}"
ml_models="logistic_regression random_forest gradient_boosting xgboost catboost"
ts_models="mlp gru lstm tcn sand grud interpnet strats"
case "${2:-all}" in
    all) ;;
    ml)  ts_models="" ;;
    ts)  ml_models="" ;;
    *)   if [[ " $ml_models " == *" $2 "* ]]; then ml_models="$2"; ts_models=""; else ml_models=""; ts_models="$2"; fi ;;
esac
prefix="${3:-label_sens}"
labels="${LABELS:-label anc_only tr_only anc_tr_both}"
ts_grids="${GRIDS:-best best_epochs}"

# MIMIC-IV: 100 most frequent labs; UKEr: all labs
if [[ "$cohort" == mimic_* ]]; then
    dataset=MIMIC_IV; feature_selection=1; feature_threshold="--feature_threshold"
else
    dataset=UKEr; feature_selection=0; feature_threshold=""
fi
failed=()

for label in $labels; do
    run_prefix="${prefix}_${label}"

    # ML models (matrices rebuilt in memory for labels other than 'label')
    for model in $ml_models; do
        python -m training.ml.ml_main \
            --action train \
            --dataset $dataset \
            --cohort $cohort \
            --model_type $model \
            --feature_selection $feature_selection \
            --oversampling minority \
            --grid_search 0 \
            --load_data 0 \
            --label $label \
            --prefix $run_prefix \
            || failed+=("$label $model")
    done

    # TS models
    for model in $ts_models; do
        for grid in $ts_grids; do
            for fold in ${FOLDS:-0 1 2 3 4}; do
                python -m training.ts.main \
                    --dataset $dataset \
                    --cohort $cohort \
                    --fold $fold \
                    --model_type $model \
                    $feature_threshold \
                    --static_threshold 0 \
                    --hid_dim_demo 32 \
                    --grid $grid \
                    --config_path config/ts_config_params_best.yaml \
                    --label $label \
                    --prefix $run_prefix \
                    || failed+=("$label $model $grid fold $fold")
            done
        done
    done
done

if [ ${#failed[@]} -gt 0 ]; then
    echo "FAILED (${#failed[@]}):"; printf '  %s\n' "${failed[@]}"; exit 1
fi
echo "all label sensitivity runs done"
