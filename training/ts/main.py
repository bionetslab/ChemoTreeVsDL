import argparse
import numpy as np
import pandas as pd

#import training.ts.dataset as dataset
from training.ts.envmanager import EnvManager

# ----------------- Parse command-line arguments -----------------
parser = argparse.ArgumentParser()

parser.add_argument("--days_before_discharge", type=int, default=14)
parser.add_argument("--dataset", type=str, default="MIMIC_IV")
parser.add_argument("--cohort", type=str, default="mimic_cohort_NF_30_days")  # or "mimic_cohort_aplasia_45_days"
parser.add_argument("--fold", type=int, default=0)
parser.add_argument("--model_type", type=str, default="strats")
parser.add_argument("--grid", type=str, default="none")
parser.add_argument("--pretrain", action="store_true", help="Enable pretraining mode")
parser.add_argument("--feature_threshold", action="store_true", help="Select top 100 features in MIMIC")
parser.add_argument("--load_ckpt_path", type=str, default=None)
parser.add_argument("--prefix", type=str, default=None)
parser.add_argument("--static_threshold", type=int, default=0)
parser.add_argument("--hid_dim_demo", type=int, default=64)
parser.add_argument("--agg_int", type=int, default=24) # with this parameter it is possible to study the effect of discretisation window on performance.
parser.add_argument("--drop_minutes", action="store_true", help="Do not consider timestamps but only days") # with this flag it is possible to study the effect of removing exact times on performance.
parser.add_argument("--freeze", action="store_true", help="Freeze all except for last layers in finetuning")
parser.add_argument("--config_path", default=None)
parser.add_argument("--split_seed", default=None)
parser.add_argument("--fast", action="store_true", help="Disable determinism for faster computation")
parser.add_argument("--risk", action="store_true", help="Risk mode: no class weights in the loss, batches stratified but not rebalanced")
parser.add_argument("--label", type=str, default="label", help="Target column of the cohort file")
                    
args = parser.parse_args()

# GRID SEARCH
envmg = EnvManager(args)
envmg.train_full()
    
    
#python -m training.ts.main.py --dataset MIMIC_IV --cohort mimic_cohort_NF_30_days --fold 0 --model_type gru --feature_threshold 1 --static_threshold 0 --hid_dim_demo 64 --prefix test

#python -m training.ts.main.py --dataset MIMIC_IV --cohort mimic_all --fold 0 --model_type strats --static_threshold 0 --hid_dim_demo 64  --feature_threshold --pretrain